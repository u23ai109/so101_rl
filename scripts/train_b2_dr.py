"""Domain distribution and development rollouts used during B2 fine-tuning."""

import io

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from envs.servo_tracking_env import ServoEffects, ServoTrackingEnv
from scripts.evaluate_b2 import GRID, run_episode

DEV = dict(nominal=GRID[0], medium=ServoEffects(2, 0.5), high=ServoEffects(3, 0.75))
INTERVAL = 100000
NOMINAL_PROB = 0.20


# --- RANDOMIZED TRAINING ENVIRONMENT ---
class RandomizedTracking(ServoTrackingEnv):
    def __init__(self, randomize=True):
        super().__init__("train")
        self.randomize = randomize

    def reset(self, *, seed=None, options=None):
        if seed is not None or not hasattr(self, "domain_rng"):
            self.domain_rng = np.random.default_rng([seed, 2317] if seed is not None else None)
        self.domain_id = (
            0
            if not self.randomize or self.domain_rng.random() < NOMINAL_PROB
            else int(self.domain_rng.integers(1, len(GRID)))
        )
        self.effects = GRID[self.domain_id]
        obs, info = super().reset(seed=seed, options=options)
        if self.effects.gain_fraction or not np.all(self.gain_factors == 1):
            raise RuntimeError("PD settings must remain nominal")
        info["domain_id"] = self.domain_id
        return obs, info

    def step(self, action):
        obs, reward, done, trunc, info = super().step(action)
        if done or trunc:
            info["domain_id"] = self.domain_id
        return obs, reward, done, trunc, info


def make_env(velocity_penalty=False, randomize=True):
    env = RandomizedTracking(randomize=randomize)
    env.velocity_penalty = velocity_penalty
    return Monitor(env)


# --- DEVELOPMENT ROLLOUTS ---
def init_eval():
    global sim, agent, version
    torch.set_num_threads(1)
    sim = ServoTrackingEnv("dev")
    agent = version = None


def dev_episode(task):
    global agent, version
    step, snapshot, setting, index = task
    if step != version:
        agent = PPO.load(io.BytesIO(snapshot), device="cpu")
        version = step
    sim.effects = DEV[setting]
    return dict(setting=setting, **run_episode(sim, agent, index))
