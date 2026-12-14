"""Gymnasium base environment for the tabletop SO-101."""

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


class SO101Env(gym.Env):
    """Six position targets in model actuator order, with contact diagnostics."""

    metadata = {"render_modes": [], "render_fps": 50}

    def __init__(self, model_path=None):
        super().__init__()
        if model_path is None:
            model_path = Path(__file__).resolve().parents[1] / "assets/so101/scene_rl.xml"
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.render_mode = None

        self.physics_dt = float(self.model.opt.timestep)
        self.control_dt = 0.02
        self.frame_skip = round(self.control_dt / self.physics_dt)
        if self.frame_skip < 1 or not np.isclose(
            self.frame_skip * self.physics_dt, self.control_dt
        ):
            raise ValueError("The control period must be a multiple of the physics timestep")

        self.ee_id = self.model.site("ee_tip").id
        joint_ids = self.model.actuator_trnid[:, 0]
        self.qpos_ids = self.model.jnt_qposadr[joint_ids]
        self.qvel_ids = self.model.jnt_dofadr[joint_ids]
        joint_ranges = self.model.jnt_range[joint_ids]
        ctrl_ranges = self.model.actuator_ctrlrange
        self.ctrl_low = np.maximum(ctrl_ranges[:, 0], joint_ranges[:, 0])
        self.ctrl_high = np.minimum(ctrl_ranges[:, 1], joint_ranges[:, 1])
        self.home = np.clip(np.zeros(self.model.nu), self.ctrl_low, self.ctrl_high)

        self.action_space = spaces.Box(-1.0, 1.0, (self.model.nu,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (2 * self.model.nu + 3,), np.float32)
        self.max_steps = 250
        self.step_count = 0
        self._geom_labels = tuple(
            f"{self.model.body(self.model.geom_bodyid[i]).name}/{self.model.geom(i).name or i}"
            for i in range(self.model.ngeom)
        )

    def _observation(self):
        observation = np.concatenate(
            (
                self.data.qpos[self.qpos_ids],
                self.data.qvel[self.qvel_ids],
                self.data.site_xpos[self.ee_id],
            ),
            dtype=np.float32,
        )
        if not np.isfinite(observation).all():
            raise RuntimeError("SO-101 simulation produced a non-finite observation")
        return observation

    def _collect_contacts(self, contacts):
        for contact in self.data.contact:
            geom1, geom2 = sorted((int(contact.geom1), int(contact.geom2)))
            pair = (self._geom_labels[geom1], self._geom_labels[geom2])
            distance = float(contact.dist)
            contacts[pair] = min(contacts.get(pair, distance), distance)

    def _info(self, contacts):
        return {
            "ee_position": self.data.site_xpos[self.ee_id].copy(),
            "collision": bool(contacts),
            "contact_pairs": sorted(contacts),
            "min_contact_distance_m": min(contacts.values(), default=None),
            "simulation_time": float(self.data.time),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        initial_position = np.clip(
            self.home + self.np_random.uniform(-0.01, 0.01, self.model.nu),
            self.ctrl_low,
            self.ctrl_high,
        )
        for pose in (initial_position, self.home):
            self.data.qpos[self.qpos_ids] = pose
            self.data.ctrl[:] = pose
            mujoco.mj_forward(self.model, self.data)
            if self.data.ncon == 0:
                break
        else:
            raise RuntimeError("Could not reset SO-101 to a contact-free home pose")

        self.step_count = 0
        return self._observation(), self._info({})

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError(f"Expected a finite action with shape {self.action_space.shape}")
        fraction = 0.5 * (np.clip(action, -1.0, 1.0) + 1.0)
        self.data.ctrl[:] = self.ctrl_low + fraction * (self.ctrl_high - self.ctrl_low)

        contacts = {}
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            self._collect_contacts(contacts)
        # Refresh the TCP and contacts at the post-integration state.
        mujoco.mj_forward(self.model, self.data)
        self._collect_contacts(contacts)

        self.step_count += 1
        truncated = self.step_count >= self.max_steps
        return self._observation(), 0.0, False, truncated, self._info(contacts)
