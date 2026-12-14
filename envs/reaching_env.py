"""B1: stationary Cartesian reaching with hardware-compatible policy inputs."""

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from envs.base_env import SO101Env
from envs.kinematics import SO101Kinematics

ROOT = Path(__file__).resolve().parents[1]

# --- GOAL AND REWARD SETTINGS ---
GOAL_STAGES = ((100_000, 0.12), (200_000, 0.20), (350_000, 0.30), (500_000, 0.45), (650_000, 0.60))
GOAL_MIN_RADIUS = 0.03
FULL_WORKSPACE_PROB = 0.05
TORQUE_FINAL = 0.02
PRECISION_WEIGHT = 0.05
PRECISION_SCALE = 0.05
MAX_STEPS = 1000
STRICT_RADIUS = 0.01
SUCCESS_REWARD = 20.0
TOLERANCE_STAGES = ((150_000, 0.04), (300_000, 0.03), (500_000, 0.02), (800_000, 0.015))
EARLY_GOAL_MIN_RADIUS = 0.05
EARLY_GOAL_END = 150_000
TIME_COST = 0.002

# --- JOINT SPEED LIMITS ---
SPEED_MODES = ("fixed", "adaptive_11mm")
NEAR_ONSET = 0.011
NEAR_MIN_RATE = 0.01
DEFAULT_MAX_RATE = 0.4


def speed_settings(mode):
    if mode not in SPEED_MODES:
        raise ValueError(f"Unknown speed mode {mode}")
    settings = dict(mode=mode, max_rate_rad_s=DEFAULT_MAX_RATE)
    if mode == "adaptive_11mm":
        settings.update(
            slowdown_distance_m=NEAR_ONSET,
            minimum_distance_m=STRICT_RADIUS,
            min_rate_fraction=NEAR_MIN_RATE / DEFAULT_MAX_RATE,
        )
    return settings


def speed_scale(distance):
    """Linear cap from 0.01 rad/s at 10 mm to 0.4 rad/s at 11 mm."""
    if distance >= NEAR_ONSET:
        return 1.0
    fraction = max(0.0, (distance - STRICT_RADIUS) / (NEAR_ONSET - STRICT_RADIUS))
    return (NEAR_MIN_RATE + (DEFAULT_MAX_RATE - NEAR_MIN_RATE) * fraction) / DEFAULT_MAX_RATE


# --- CURRICULUM SCHEDULES ---
def tolerance_radius(step):
    return next((radius for end, radius in TOLERANCE_STAGES if step < end), STRICT_RADIUS)


def goal_min_radius(step):
    return EARLY_GOAL_MIN_RADIUS if step < EARLY_GOAL_END else GOAL_MIN_RADIUS


def goal_radius(step):
    return next((radius for end, radius in GOAL_STAGES if step < end), None)


def restricted_voxel_pool(order, offsets, distances, radius, minimum=GOAL_MIN_RADIUS):
    """Keep only eligible points, preserving uniform sampling across occupied voxels."""
    group = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    eligible = (distances[order] >= minimum) & (distances[order] <= radius)
    counts = np.bincount(group[eligible], minlength=len(offsets) - 1)
    return order[eligible], np.r_[0, np.cumsum(counts[counts > 0])]


# --- REWARD TERMS ---
def precision_penalty(distance, weight=PRECISION_WEIGHT):
    return float(-weight * np.tanh(distance / PRECISION_SCALE))


def torque_weight(step):
    alpha = np.clip((step - 250_000) / 500_000, 0.0, 1.0)
    return float(0.005 + (TORQUE_FINAL - 0.005) * alpha)


# --- JOINT COMMAND LIMITS ---
def bounded_command(previous, measured, action, low, high, max_delta, max_tracking_error):
    proposed = previous + np.clip(action, -1.0, 1.0) * max_delta
    # Pull back accumulated tracking error, without violating the command-rate limit.
    proposed = np.clip(proposed, measured - max_tracking_error, measured + max_tracking_error)
    proposed = np.clip(proposed, previous - max_delta, previous + max_delta)
    return np.clip(proposed, low, high)


class SO101ReachingEnv(SO101Env):
    """Only FK and joint measurements enter the policy; solver data enters reward/info."""

    def __init__(
        self,
        model_path=None,
        workspace_path=None,
        max_steps=MAX_STEPS,
        max_rate=DEFAULT_MAX_RATE,
        max_tracking_error=0.05,
        fixed_torque_weight=None,
        goal_curriculum=False,
        tolerance_curriculum=False,
        *,
        speed_mode="fixed",
    ):
        if speed_mode not in SPEED_MODES:
            raise ValueError(f"Unknown speed mode {speed_mode}")
        super().__init__(model_path=model_path)
        self.speed_mode = speed_mode
        self.fk = SO101Kinematics()

        # --- ARM AND GRIPPER ---
        self.arm_ids = np.array([self.model.actuator(n).id for n in self.fk.joint_names])
        self.arm_jids = np.array([self.model.joint(n).id for n in self.fk.joint_names])
        self.arm_qids = self.model.jnt_qposadr[self.arm_jids]
        self.arm_vids = self.model.jnt_dofadr[self.arm_jids]
        self.gripper_id = self.model.actuator("gripper").id
        self.gripper_qid = self.model.jnt_qposadr[self.model.joint("gripper").id]
        self.gripper_angle = float(
            np.clip(0.0, self.ctrl_low[self.gripper_id], self.ctrl_high[self.gripper_id])
        )

        self.low, self.high = (
            self.ctrl_low[self.arm_ids].copy(),
            self.ctrl_high[self.arm_ids].copy(),
        )
        self.arm_home = self.home[self.arm_ids].copy()
        self.mid, self.half_range = (self.low + self.high) / 2, (self.high - self.low) / 2
        self.torque_limits = np.max(np.abs(self.model.actuator_forcerange[self.arm_ids]), axis=1)
        if not np.all(self.model.actuator_forcelimited[self.arm_ids]) or np.any(
            self.torque_limits <= 0
        ):
            raise ValueError("Expected active positive actuator force limits")

        self.base_id = self.model.site("baseframe").id
        self.target_id = self.model.site("target").id
        if self.model.site_bodyid[self.target_id] != 0:
            raise ValueError("Expected a world-attached target marker")

        # --- CONTROL LIMITS AND HOLD TIME ---
        self.max_steps = int(max_steps)
        self.max_delta = float(max_rate * self.control_dt)
        self.max_tracking_error = float(max_tracking_error)
        if self.max_steps < 1 or self.max_delta <= 0 or self.max_tracking_error <= 0:
            raise ValueError("Invalid horizon or command limits")
        self.success_radius = STRICT_RADIUS
        self.tolerance_curriculum = bool(tolerance_curriculum)
        self.hold_required = round(0.5 / self.physics_dt)
        if not np.isclose(self.hold_required * self.physics_dt, 0.5):
            raise ValueError("Physics timestep must divide the hold duration")

        self.training_step = 0
        self.fixed_torque_weight = fixed_torque_weight
        if fixed_torque_weight is not None and (
            not np.isfinite(fixed_torque_weight) or fixed_torque_weight < 0
        ):
            raise ValueError("Invalid fixed torque weight")

        self.action_space = spaces.Box(-1.0, 1.0, (5,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (29,), dtype=np.float32)

        # --- REACHABLE TARGETS ---
        path = (
            Path(workspace_path)
            if workspace_path is not None
            else ROOT / "results/workspace/workspace_train.npz"
        )
        with np.load(path, allow_pickle=False) as pool:
            self.goals = np.asarray(pool["tcp"], dtype=np.float64)
            if not np.isclose(float(pool["gripper_angle"]), self.gripper_angle):
                raise ValueError("Workspace gripper angle does not match environment")
            if "voxel_order" in pool and "voxel_offsets" in pool:
                self.voxel_order = pool["voxel_order"].astype(np.int64)
                self.voxel_offsets = pool["voxel_offsets"].astype(np.int64)
            else:
                # Evaluation file: one supplied goal per group.
                self.voxel_order = np.arange(len(self.goals))
                self.voxel_offsets = np.arange(len(self.goals) + 1)
        if (
            self.goals.ndim != 2
            or self.goals.shape[1] != 3
            or not len(self.goals)
            or not np.isfinite(self.goals).all()
        ):
            raise ValueError("Invalid Cartesian goal pool")
        if (
            len(self.voxel_offsets) < 2
            or self.voxel_offsets[0] != 0
            or self.voxel_offsets[-1] != len(self.goals)
            or np.any(np.diff(self.voxel_offsets) <= 0)
            or not np.array_equal(np.sort(self.voxel_order), np.arange(len(self.goals)))
        ):
            raise ValueError("Invalid voxel index")

        # --- GOAL SAMPLING BY TRAINING STAGE ---
        self.goal_curriculum = bool(goal_curriculum)
        self.goal_distances = np.linalg.norm(self.goals - self.fk.forward(self.arm_home), axis=1)
        self.curriculum_pools = {}
        if self.goal_curriculum:
            for _, radius in GOAL_STAGES:
                for minimum in (GOAL_MIN_RADIUS, EARLY_GOAL_MIN_RADIUS):
                    order, offsets = restricted_voxel_pool(
                        self.voxel_order, self.voxel_offsets, self.goal_distances, radius, minimum
                    )
                    if len(order) == 0:
                        raise ValueError(
                            f"No workspace goals in curriculum band {minimum}–{radius} m"
                        )
                    self.curriculum_pools[(radius, minimum)] = (order, offsets)
        self._done = True

    def set_training_step(self, step):
        """Call from trainer using aggregate SB3 timesteps, across workers."""
        self.training_step = max(0, int(step))

    def _reference_tcp(self):
        base_pos = self.data.site_xpos[self.base_id]
        base_rot = self.data.site_xmat[self.base_id].reshape(3, 3)
        return base_rot.T @ (self.data.site_xpos[self.ee_id] - base_pos)

    def _observation(self):
        q = self.data.qpos[self.arm_qids]
        tcp = self.fk.forward(q)
        obs = np.concatenate(
            (
                (q - self.mid) / self.half_range,
                self.data.qvel[self.arm_vids] / 4.0,
                tcp / 0.5,
                self.goal / 0.5,
                (self.goal - tcp) / 0.5,
                self.previous_action,
                (self.command - self.mid) / self.half_range,
            )
        ).astype(np.float32)
        if not np.isfinite(obs).all():
            raise RuntimeError("Non-finite observation")
        return obs

    def _sample_goal(self):
        radius = self.episode_goal_radius
        order, offsets = self.voxel_order, self.voxel_offsets
        self.goal_sampling_mode = "full"
        if radius is not None and self.np_random.random() >= FULL_WORKSPACE_PROB:
            order, offsets = self.curriculum_pools[(radius, self.episode_goal_min)]
            self.goal_sampling_mode = "restricted"

        # Choose the branch once, then reject already-satisfied training starts
        # within that branch. Evaluation sampling and explicit goal overrides are unchanged.
        start_tcp = self._reference_tcp()
        for _ in range(1000):
            v = int(self.np_random.integers(len(offsets) - 1))
            j = int(self.np_random.integers(offsets[v], offsets[v + 1]))
            idx = int(order[j])
            training = self.goal_curriculum or self.tolerance_curriculum
            if not training or np.linalg.norm(self.goals[idx] - start_tcp) > self.success_radius:
                return idx
        raise RuntimeError("Unable to sample a training goal outside the success radius")

    def reset(self, *, seed=None, options=None):
        # Reuse the model/interface from Part A, not its six-action reset/step implementation.
        gym.Env.reset(self, seed=seed)
        options = {} if options is None else options
        mujoco.mj_resetData(self.model, self.data)
        q = self.arm_home.copy()
        if not options.get("exact_home", False):
            q = np.clip(q + self.np_random.uniform(-0.01, 0.01, 5), self.low, self.high)
        for pose in (q, self.arm_home):
            self.data.qpos[self.arm_qids] = pose
            self.data.qpos[self.gripper_qid] = self.gripper_angle
            self.data.ctrl[self.arm_ids] = pose
            self.data.ctrl[self.gripper_id] = self.gripper_angle
            mujoco.mj_forward(self.model, self.data)
            if self.data.ncon == 0:
                break
        else:
            raise RuntimeError("No contact-free reset pose")

        self.command = self.data.ctrl[self.arm_ids].copy()
        self.previous_step = np.zeros(5, dtype=np.float64)
        self.step_limit = self.max_delta
        self.command_rate_change = 0.0
        self.previous_action = np.zeros(5, dtype=np.float64)

        # --- GOAL AND TOLERANCE FOR THIS EPISODE ---
        self.success_radius = (
            tolerance_radius(self.training_step) if self.tolerance_curriculum else STRICT_RADIUS
        )
        self.episode_goal_radius = goal_radius(self.training_step) if self.goal_curriculum else None
        self.episode_goal_min = goal_min_radius(self.training_step)
        self.goal_index = None
        self.goal_sampling_mode = "override"

        if "goal" in options:  # Diagnostic override; never used by nominal trainer.
            if "goal_index" in options:
                raise ValueError("Choose goal or goal_index, not both")
            self.goal = np.asarray(options["goal"], dtype=np.float64).copy()
            if self.goal.shape != (3,) or not np.isfinite(self.goal).all():
                raise ValueError("Expected finite 3D base-frame goal")
        else:
            self.goal_index = (
                int(options["goal_index"]) if "goal_index" in options else self._sample_goal()
            )
            if not 0 <= self.goal_index < len(self.goals):
                raise IndexError("Invalid goal index")
            self.goal = self.goals[self.goal_index].copy()

        self.model.site_pos[self.target_id] = (
            self.data.site_xpos[self.base_id]
            + self.data.site_xmat[self.base_id].reshape(3, 3) @ self.goal
        )
        mujoco.mj_forward(self.model, self.data)

        # --- INITIAL DISTANCE AND HOLD COUNTERS ---
        self.step_count = 0
        self.hold_ticks = 0
        self.previous_tcp = self.fk.forward(self.data.qpos[self.arm_qids])
        self.distance = float(np.linalg.norm(self.previous_tcp - self.goal))
        if self.speed_mode != "fixed":
            self.step_limit = self.max_delta * speed_scale(self.distance)
        true_distance = float(np.linalg.norm(self._reference_tcp() - self.goal))
        self.inside = true_distance <= self.success_radius
        self.strict_inside = true_distance <= STRICT_RADIUS
        self.strict_hold_ticks = 0
        self.max_hold_ticks = 0
        self.max_strict_hold_ticks = 0
        self.min_true_distance = true_distance
        self.tcp_speed = 0.0
        self._done = False
        self.last_obs = self._observation()
        return self.last_obs.copy(), self._task_info(
            {}, False, False, "running", 0.0, 0.0, 0.0, {}, self.distance
        )

    def _contact_sample(self, contacts):
        """All candidate contacts logged; penetration or solved normal load is unsafe."""
        unsafe, force_sum = False, 0.0
        wrench = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = sorted((int(c.geom1), int(c.geom2)))
            pair = (self._geom_labels[g1], self._geom_labels[g2])
            d = float(c.dist)
            contacts[pair] = min(contacts.get(pair, d), d)
            wrench[:] = 0
            if c.efc_address >= 0:
                mujoco.mj_contactForce(self.model, self.data, i, wrench)
            f = max(0.0, float(wrench[0]))
            if d <= 0.0 or f > 1e-6:
                unsafe = True
                force_sum += f
        return unsafe, force_sum

    def _task_info(
        self,
        contacts,
        collision,
        success,
        reason,
        torque_effort,
        peak_force,
        action_change,
        terms,
        distance,
    ):
        true_tcp = self._reference_tcp().copy() if reason != "numerical_failure" else None
        return {
            "is_success": bool(success),
            "termination_reason": reason,
            "goal": self.goal.copy(),
            "goal_index": self.goal_index,
            "ee_position": true_tcp,
            "distance_m": float(distance),
            "true_distance_m": (
                float(np.linalg.norm(true_tcp - self.goal)) if true_tcp is not None else None
            ),
            "hold_seconds": self.hold_ticks * self.physics_dt,
            "simulation_time": float(self.data.time) if np.isfinite(self.data.time) else None,
            "collision": bool(collision),
            "contact_pairs": sorted(contacts),
            "min_contact_distance_m": min(contacts.values(), default=None),
            "peak_contact_force_N": float(peak_force),
            "torque_effort": float(torque_effort),
            "torque_weight": (
                self.fixed_torque_weight
                if self.fixed_torque_weight is not None
                else torque_weight(self.training_step)
            ),
            "action_change": float(action_change),
            "reward_terms": terms,
            "commanded_q": self.command.copy(),
            "goal_sampling_mode": self.goal_sampling_mode,
            "goal_curriculum_radius_m": self.episode_goal_radius,
            "success_radius_m": self.success_radius,
            "strict_success": bool(success and self.strict_hold_ticks >= self.hold_required),
            "strict_hold_seconds": self.strict_hold_ticks * self.physics_dt,
            "max_hold_seconds": self.max_hold_ticks * self.physics_dt,
            "max_strict_hold_seconds": self.max_strict_hold_ticks * self.physics_dt,
            "min_true_distance_m": self.min_true_distance,
            "tcp_speed_m_s": self.tcp_speed,
            "command_rate_limit_rad_s": self.step_limit / self.control_dt,
            "command_rate_change_rad_s": self.command_rate_change,
        }

    def _servo_target(self, command):
        """Convert the rate-limited arm command to actuator input."""
        return command

    def step(self, action):
        if self._done:
            raise RuntimeError("Reset required after episode end")

        a = np.asarray(action, dtype=np.float64)
        if a.shape != (5,) or not np.isfinite(a).all():
            raise ValueError("Expected five finite actions")
        a = np.clip(a, -1.0, 1.0)
        change = float(np.mean(np.abs(a - self.previous_action)))

        # --- ABSOLUTE TARGETS AND SPEED LIMITS ---
        # Use pre-step FK error, just like the observation, even during curriculum.
        self.step_limit = self.max_delta
        if self.speed_mode != "fixed":
            self.step_limit *= speed_scale(self.distance)

        # The policy chooses absolute positions. The servo receives a bounded step.
        desired = np.clip(self.mid + a * self.half_range, self.low, self.high)
        increment = np.clip((desired - self.command) / self.step_limit, -1.0, 1.0)
        old_command = self.command
        self.command = bounded_command(
            old_command,
            self.data.qpos[self.arm_qids],
            increment,
            self.low,
            self.high,
            self.step_limit,
            self.max_tracking_error,
        )

        step = self.command - old_command
        self.command_rate_change = float(
            np.mean(np.abs(step - self.previous_step)) / self.control_dt
        )
        self.previous_step = step
        self.data.ctrl[self.arm_ids] = self._servo_target(self.command)
        self.data.ctrl[self.gripper_id] = self.gripper_angle

        # --- PHYSICS AND CONTACT CHECKS ---
        old_hold_ticks = self.hold_ticks
        start_time = float(self.data.time)
        contacts = {}
        peak_force, efforts = 0.0, []
        collision, invalid, joint_violation = False, False, False

        for _ in range(self.frame_skip):
            old_time = float(self.data.time)
            mujoco.mj_step(self.model, self.data)
            if not (
                np.isfinite(self.data.qpos).all()
                and np.isfinite(self.data.qvel).all()
                and np.isfinite(self.data.actuator_force).all()
                and np.isclose(self.data.time - old_time, self.physics_dt, atol=1e-9)
            ):
                invalid = True
                break

            # mj_step's contact/force solution corresponds to the pre-integration state.
            hit, force = self._contact_sample(contacts)
            collision |= hit
            peak_force = max(peak_force, force)
            efforts.append(
                float(np.mean((self.data.actuator_force[self.arm_ids] / self.torque_limits) ** 2))
            )

            # Refresh the post-integration Cartesian position for the 2 ms hold test.
            mujoco.mj_kinematics(self.model, self.data)
            true_distance = float(np.linalg.norm(self._reference_tcp() - self.goal))
            self.min_true_distance = min(self.min_true_distance, true_distance)
            within = true_distance <= self.success_radius
            strict_within = true_distance <= STRICT_RADIUS
            self.hold_ticks = self.hold_ticks + 1 if within and self.inside else 0
            self.strict_hold_ticks = (
                self.strict_hold_ticks + 1 if strict_within and self.strict_inside else 0
            )
            self.inside = bool(within)
            self.strict_inside = bool(strict_within)
            self.max_hold_ticks = max(self.max_hold_ticks, self.hold_ticks)
            self.max_strict_hold_ticks = max(self.max_strict_hold_ticks, self.strict_hold_ticks)

            q = self.data.qpos[self.arm_qids]
            limits = self.model.jnt_range[self.arm_jids]
            joint_violation = bool(
                np.any(q < limits[:, 0] - np.deg2rad(5)) or np.any(q > limits[:, 1] + np.deg2rad(5))
            )
            if collision or joint_violation:
                break

        if not invalid:
            # Check the last integrated state as well; do not double-count effort.
            mujoco.mj_forward(self.model, self.data)
            invalid = not (
                np.isfinite(self.data.qpos).all()
                and np.isfinite(self.data.qvel).all()
                and np.isfinite(self.data.site_xpos[self.ee_id]).all()
            )
            if not invalid:
                hit, force = self._contact_sample(contacts)
                collision |= hit
                peak_force = max(peak_force, force)

        self.step_count += 1
        self.previous_action = a.copy()
        effort = float(np.mean(efforts)) if efforts else 0.0

        if invalid:
            self._done = True
            terms = {"failure": -75.0, "time": -TIME_COST}
            info = self._task_info(
                contacts,
                collision,
                False,
                "numerical_failure",
                effort,
                peak_force,
                change,
                terms,
                self.distance,
            )
            return self.last_obs.copy(), float(sum(terms.values())), True, False, info

        # --- TIP MOTION AND EPISODE OUTCOME ---
        tcp = self.fk.forward(self.data.qpos[self.arm_qids])
        distance = float(np.linalg.norm(tcp - self.goal))
        self.tcp_speed = float(
            np.linalg.norm(tcp - self.previous_tcp)
            / max(float(self.data.time) - start_time, self.physics_dt)
        )
        self.previous_tcp = tcp

        failure = collision or joint_violation
        success = self.hold_ticks >= self.hold_required and not failure
        terminated = bool(failure or success)
        truncated = bool(self.step_count >= self.max_steps and not terminated)

        # --- B1 REWARD ---
        weight = (
            self.fixed_torque_weight
            if self.fixed_torque_weight is not None
            else torque_weight(self.training_step)
        )
        terms = {
            "distance": -0.05 * min(distance / 0.5, 1.0),
            "progress": 10.0 * (self.distance - distance),
            "precision": precision_penalty(distance),
            "time": -TIME_COST,
            "hold": (
                2.0
                * (
                    min(self.hold_ticks, self.hold_required)
                    - min(old_hold_ticks, self.hold_required)
                )
                / self.hold_required
            ),
            "smoothness": -0.01 * change,
            "torque": -weight * effort,
            "contact_force": -2.0 * min(peak_force / 10.0, 5.0),
            "failure": -75.0 if failure else 0.0,
            "success": SUCCESS_REWARD if success else 0.0,
        }

        self.distance = distance
        reason = (
            "collision"
            if collision
            else "joint_limit"
            if joint_violation
            else "success"
            if success
            else "timeout"
            if truncated
            else "running"
        )
        self._done = terminated or truncated
        self.last_obs = self._observation()
        info = self._task_info(
            contacts, collision, success, reason, effort, peak_force, change, terms, distance
        )
        return self.last_obs.copy(), float(sum(terms.values())), terminated, truncated, info
