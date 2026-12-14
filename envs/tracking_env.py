"""B2 track 4. Clock-driven references and a nominal SO-101 tracking environment."""

from dataclasses import dataclass, asdict
import json

from gymnasium import spaces
import mujoco
import numpy as np

from envs.reaching_env import SO101ReachingEnv, TORQUE_FINAL, DEFAULT_MAX_RATE, ROOT

OUTPUT = ROOT / "results/b2/nominal"
BANK = OUTPUT / "paths.json"

# --- TRACKING TIMING AND TOLERANCE ---
DT = 0.02
LOOPS = 3
APPROACH_STEPS = 250
TOLERANCE = 0.020
SIGMA = 0.020

# Short periods are paired with smaller paths to keep speed physically feasible.
SCHEDULE = ((0.025, 8), (0.025, 4), (0.05, 8), (0.05, 6))


@dataclass(frozen=True)
class PathSpec:
    shape: str
    center: tuple
    radius: float
    period: int
    phase: float
    direction: int

    @property
    def steps(self):
        return round(self.period / DT)

    def cycle(self):
        """One period including the seam, in base coordinates."""
        omega = self.direction * 2 * np.pi / self.period
        angle = self.phase + np.arange(self.steps + 1) * DT * omega
        zero = np.zeros_like(angle)
        if self.shape == "circle":
            z = np.cos(angle)
            dz = -np.sin(angle)
        elif self.shape == "eight":
            z = 0.5 * np.sin(2 * angle)
            dz = np.cos(2 * angle)
        else:
            raise ValueError(self.shape)
        xyz = self.center + self.radius * np.column_stack((zero, np.sin(angle), z))
        velocity = self.radius * omega * np.column_stack((zero, np.cos(angle), dz))
        return xyz, velocity


# --- PATH FEASIBILITY ---
def reference_poses(fk, xyz):
    """Solve base yaw and a planar two-link arm with both wrists at zero."""
    base, shoulder, elbow = fk.anchors[:3]
    link1 = (elbow - shoulder)[[0, 2]]
    link2 = (fk.tcp_reference - elbow)[[0, 2]]
    a, b = np.linalg.norm(link1), np.linalg.norm(link2)
    dx, dy = (xyz[:, :2] - base[:2]).T
    offset = fk.tcp_reference[1] - base[1]
    radial_squared = dx**2 + dy**2 - offset**2
    if np.any(radial_squared <= 0):
        return None
    radial = np.sqrt(radial_squared)
    pan = np.arctan2(offset, radial) - np.arctan2(dy, dx)
    x = radial - (shoulder[0] - base[0])
    z = xyz[:, 2] - shoulder[2]
    cosine = (x * x + z * z - a * a - b * b) / (2 * a * b)
    if np.any(np.abs(cosine) > 1):
        return None
    bend = np.arccos(cosine)
    upper = np.arctan2(z, x) + np.arctan2(b * np.sin(bend), a + b * cosine)
    neutral = np.arctan2(link1[1], link1[0])
    lift = neutral - upper
    flex = bend - (neutral - np.arctan2(link2[1], link2[0]))
    return np.column_stack((pan, lift, flex, np.zeros((len(pan), 2))))


def check_cycle(env, spec):
    xyz, _ = spec.cycle()
    poses = reference_poses(env.fk, xyz)
    if poses is None or np.any(poses < env.low) or np.any(poses > env.high):
        return None
    max_rate = np.max(np.abs(np.diff(poses, axis=0))) / DT
    if max_rate > DEFAULT_MAX_RATE or not np.allclose(poses[0], poses[-1]):
        return None
    for q, point in zip(poses, xyz):
        env.data.qpos[env.arm_qids] = q
        mujoco.mj_fwdPosition(env.model, env.data)
        if env.data.ncon:
            return None
        if np.linalg.norm(env._reference_tcp() - point) > 1e-6:
            raise ValueError("Reference IK differs from the measured jaw tip")
    return float(max_rate)


# --- TRAINING AND EVALUATION PATHS ---
def generate_paths():
    """Balance shapes and speeds. Each split uses independent centres and phases."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    bank = {}
    with SO101ReachingEnv() as env:
        env.reset(seed=0)
        for name, size, seed in (
            ("train", 640, 3210),
            ("dev", 16, 3211),
            ("comparison", 200, 3212),
        ):
            rng = np.random.default_rng(seed)
            bank[name] = []
            for i in range(size):
                radius, period = SCHEDULE[(i // 2) % len(SCHEDULE)]
                shape = ("circle", "eight")[i % 2]
                for _ in range(200):
                    center = tuple(rng.uniform([0.30, -0.115, 0.155], [0.409, 0.115, 0.315]))
                    spec = PathSpec(
                        shape,
                        center,
                        radius,
                        period,
                        float(rng.uniform(0, 2 * np.pi)),
                        int(rng.choice([-1, 1])),
                    )
                    rate = check_cycle(env, spec)
                    if rate is not None:
                        bank[name].append(dict(path=asdict(spec), peak_rad_s=rate))
                        break
                else:
                    raise RuntimeError(f"No feasible {shape} for radius {radius}, period {period}")
            print(
                name,
                size,
                "valid paths, peak rad/s",
                max(p["peak_rad_s"] for p in bank[name]),
                flush=True,
            )
    tmp = BANK.with_suffix(".tmp")
    tmp.write_text(json.dumps(bank, indent=2))
    tmp.replace(BANK)


def paths(split):
    return [PathSpec(**row["path"]) for row in json.loads(BANK.read_text())[split]]


# --- MOVING TARGET ENVIRONMENT ---
class TrackingEnv(SO101ReachingEnv):
    velocity_penalty = False

    def __init__(self, split="train"):
        super().__init__(
            speed_mode="fixed", fixed_torque_weight=TORQUE_FINAL, max_rate=DEFAULT_MAX_RATE
        )
        if self.control_dt != DT:
            raise ValueError("Path sampling and control frequency must agree")
        self.paths = paths(split)
        self.observation_space = spaces.Box(-np.inf, np.inf, (32,), dtype=np.float32)
        # Disable B1's stationary hold termination. Safety checks still run every 2 ms.
        self.hold_required = 10**9

    def observation(self):
        velocity = (
            self.velocities[self.tick % self.trajectory.steps] if self.tracking else np.zeros(3)
        )
        return np.concatenate((self.last_obs, velocity / 0.1)).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        options = options or {}
        if "path_index" in options:
            self.index = int(options["path_index"])
        else:
            if seed is not None:
                self.path_rng = np.random.default_rng(seed)
            elif not hasattr(self, "path_rng"):
                self.path_rng = np.random.default_rng()
            self.index = int(self.path_rng.integers(len(self.paths)))
        if not 0 <= self.index < len(self.paths):
            raise ValueError("Unknown trajectory")

        self.trajectory = self.paths[self.index]
        self.points, self.velocities = self.trajectory.cycle()
        self.tick = 0
        self.duration = LOOPS * self.trajectory.steps
        self.max_steps = APPROACH_STEPS + self.duration

        _, info = super().reset(
            seed=seed,
            options={"goal": self.points[0], "exact_home": options.get("exact_home", False)},
        )

        self.approach_ok = info["true_distance_m"] <= TOLERANCE
        self.tracking = self.approach_ok
        self.approach_steps = 0
        info.update(
            path_index=self.index,
            approach_ok=self.approach_ok,
            tracking=self.tracking,
            tracking_step=0,
            target_velocity=self.velocities[0].copy() if self.tracking else np.zeros(3),
        )
        return self.observation(), info

    def step(self, action):
        if self._done:
            raise RuntimeError("Reset required after episode end")

        moving = self.tracking
        previous_action = self.previous_action
        prior_increment = self.previous_step.copy() if self.velocity_penalty else None

        # --- TARGET MOTION ---
        if moving:
            self.tick += 1
            # Policy sees p(t) and v(t). Score the integrated arm against p(t+dt).
            self.goal = self.points[self.tick % self.trajectory.steps].copy()
            rotation = self.data.site_xmat[self.base_id].reshape(3, 3)
            self.model.site_pos[self.target_id] = (
                self.data.site_xpos[self.base_id] + rotation @ self.goal
            )
        else:
            self.approach_steps += 1

        # --- ARM MOTION AND APPROACH DEADLINE ---
        _, _, terminated, _, info = super().step(action)
        if info["termination_reason"] == "numerical_failure":
            raise FloatingPointError("Nonfinite MuJoCo state")
        distance = info["true_distance_m"]
        if not moving and not terminated:
            self.approach_ok = distance <= TOLERANCE
            self.tracking = self.approach_ok or self.approach_steps >= APPROACH_STEPS

        # --- SMOOTHNESS PENALTY ---
        if self.velocity_penalty:
            # Each issued increment is v_cmd * dt. Normalize by the 0.4 rad/s cap * dt.
            # Both increments are downstream of joint, speed and tracking limits.
            smooth = np.mean(((self.previous_step - prior_increment) / self.max_delta) ** 2)
        else:
            smooth = np.mean((self.previous_action - previous_action) ** 2)

        # --- B2 REWARD ---
        # A nonpositive approach reward prevents collecting extra return by waiting.
        terms = dict(
            precision=float(np.exp(-0.5 * (distance / SIGMA) ** 2)),
            distance=-2.0 * distance,
            smoothness=-0.05 * float(smooth),
            effort=-0.01 * info["torque_effort"],
            approach=0.0 if moving else -1.0,
            failure=-75.0 if terminated else 0.0,
        )

        # --- EPISODE OUTCOME ---
        complete = self.tick == self.duration and not terminated
        self._done = bool(terminated or complete)
        reason = (
            info["termination_reason"] if terminated else ("complete" if complete else "running")
        )

        tracking_info = dict(
            path_index=self.index,
            tracking=moving,
            tracking_step=self.tick,
            approach_ok=self.approach_ok,
            approach_steps=self.approach_steps,
            termination_reason=reason,
            true_distance_m=distance,
            goal=self.goal.copy(),
            target_velocity=(
                self.velocities[self.tick % self.trajectory.steps].copy()
                if self.tracking
                else np.zeros(3)
            ),
            reward_terms=terms,
        )
        for key in (
            "collision",
            "contact_pairs",
            "ee_position",
            "action_change",
            "commanded_q",
            "simulation_time",
        ):
            tracking_info[key] = info[key]
        return self.observation(), float(sum(terms.values())), self._done, False, tracking_info


if __name__ == "__main__":
    generate_paths()
