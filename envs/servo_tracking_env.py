"""B2 command delay, setpoint backlash and per-joint PD gain variation."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from envs.tracking_env import TrackingEnv


@dataclass(frozen=True)
class ServoEffects:
    delay_steps: int = 0
    backlash_deg: float = 0.0
    gain_fraction: float = 0.0

    def __post_init__(self):
        if not isinstance(self.delay_steps, (int, np.integer)) or self.delay_steps < 0:
            raise ValueError("Delay must be a nonnegative count of control intervals")
        if not np.isfinite(self.backlash_deg) or self.backlash_deg < 0:
            raise ValueError("Backlash half-width must be finite and nonnegative")
        if not 0 <= self.gain_fraction < 1:
            raise ValueError("Gain variation must be in [0, 1)")


class ServoTrackingEnv(TrackingEnv):
    def __init__(self, split="comparison", effects=ServoEffects()):
        super().__init__(split)
        self.effects = effects
        self.nominal_kp = self.model.actuator_gainprm[self.arm_ids, 0].copy()
        self.nominal_kd = -self.model.actuator_biasprm[self.arm_ids, 2].copy()
        if not np.allclose(self.nominal_kp, -self.model.actuator_biasprm[self.arm_ids, 1]):
            raise ValueError("Expected MuJoCo position actuators")

    def reset(self, *, seed=None, options=None):
        # Use an independent stream so perturbations cannot change the initial pose.
        if seed is not None or not hasattr(self, "servo_rng"):
            entropy = [seed, 3417] if seed is not None else None
            self.servo_rng = np.random.default_rng(entropy)

        draw = self.servo_rng.uniform(-1.0, 1.0, size=(2, len(self.arm_ids)))
        self.gain_factors = 1.0 + self.effects.gain_fraction * draw
        kp = self.nominal_kp * self.gain_factors[0]
        kd = self.nominal_kd * self.gain_factors[1]

        # Preserve the zero-error equilibrium of kp * (target - q) - kd * qdot.
        ids = self.arm_ids
        self.model.actuator_gainprm[ids, 0] = kp
        self.model.actuator_biasprm[ids, 1] = -kp
        self.model.actuator_biasprm[ids, 2] = -kd

        obs, info = super().reset(seed=seed, options=options)
        self.delay = deque(self.command.copy() for _ in range(self.effects.delay_steps))
        self.half_width = np.deg2rad(self.effects.backlash_deg)
        self.effective = self.command.copy()
        return obs, info

    def _servo_target(self, command):
        # The policy observes its issued command, while MuJoCo sees the delayed setpoint.
        self.delay.append(command.copy())
        delayed = self.delay.popleft()

        # A reversal traverses twice the half-width before the setpoint follows again.
        self.effective = np.clip(
            self.effective, delayed - self.half_width, delayed + self.half_width
        )
        return self.effective
