"""Train the B1 V4 absolute joint policy with timed goal and tolerance schedules."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from envs.reaching_env import SO101ReachingEnv, TORQUE_FINAL, STRICT_RADIUS, speed_settings
from scripts.evaluate_b1 import ROOT


def make_env():
    return Monitor(SO101ReachingEnv(goal_curriculum=True, tolerance_curriculum=True))


class TrainingDiagnostics(BaseCallback):
    def __init__(self, output, dev_count, interval):
        super().__init__()
        self.output = output
        self.interval = interval
        self.dev = SO101ReachingEnv(fixed_torque_weight=TORQUE_FINAL)

        # --- FIXED DEVELOPMENT TARGETS ---
        rng = np.random.default_rng(9251)
        groups = rng.choice(len(self.dev.voxel_offsets) - 1, size=dev_count, replace=False)
        self.indices = [
            int(
                self.dev.voxel_order[
                    rng.integers(self.dev.voxel_offsets[v], self.dev.voxel_offsets[v + 1])
                ]
            )
            for v in groups
        ]

        self.best = (-1.0, -float("inf"))
        self.last_sync = 0
        self.last_check = -1
        self.next_check = interval
        (self.output / "development_goals.json").write_text(json.dumps(self.indices))

    def _on_step(self):
        if self.num_timesteps - self.last_sync >= 1024:
            self.training_env.env_method("set_training_step", self.num_timesteps)
            self.last_sync = self.num_timesteps
        return True

    def _on_rollout_start(self):
        # Evaluate only at a rollout boundary, after the preceding PPO update.
        if self.num_timesteps >= self.next_check:
            self.checkpoint_and_evaluate()
            self.next_check = (self.num_timesteps // self.interval + 1) * self.interval

    def checkpoint_and_evaluate(self):
        t = self.num_timesteps
        if t == self.last_check:
            return
        self.last_check = t

        rows = []
        for i, idx in enumerate(self.indices):
            obs, _ = self.dev.reset(seed=12000 + i, options={"goal_index": idx})
            total = 0.0
            while True:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, term, trunc, info = self.dev.step(action)
                total += reward
                if term or trunc:
                    break
            if info["true_distance_m"] is None:
                raise RuntimeError("Invalid development rollout")
            rows.append(
                (
                    info["is_success"],
                    info["true_distance_m"] * 1000,
                    info["min_true_distance_m"] <= STRICT_RADIUS,
                    total,
                )
            )

        success, error, entered, returns = np.mean(rows, axis=0)
        m = dict(
            timesteps=t,
            episodes=len(rows),
            success_rate=float(success),
            mean_final_error_mm=float(error),
            physics_ever_within_10mm_rate=float(entered),
            mean_return=float(returns),
        )

        with (self.output / "development_metrics.csv").open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=m)
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(m)
        print(m, flush=True)

        score = (success, -error)
        if score > self.best:
            self.best = score
            self.model.save(self.output / "best_development.zip")
            (self.output / "best_development.json").write_text(json.dumps(m, indent=2))

    def _on_training_end(self):
        self.checkpoint_and_evaluate()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=2_000_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--envs", type=int, default=6)
    p.add_argument("--run", help="New output directory name under results/b1")
    p.add_argument("--dev-count", type=int, default=32)
    p.add_argument("--interval", type=int, default=50_000)
    args = p.parse_args()

    if min(args.steps, args.envs, args.dev_count, args.interval) < 1:
        p.error("Counts must be positive")
    name = args.run or f"b1_v4_absolute_seed{args.seed}"
    if name in (".", "..") or Path(name).name != name:
        p.error("Use a simple run name")

    out = ROOT / "results/b1" / name
    if out.exists():
        p.error(f"Results exist at {out}. Choose a new --run.")
    out.mkdir(parents=True)

    # --- PARALLEL ENVIRONMENTS ---
    torch.set_num_threads(1)
    env = (
        DummyVecEnv([make_env])
        if args.envs == 1
        else SubprocVecEnv([make_env] * args.envs, start_method="spawn")
    )

    # --- PPO TRAINING ---
    callback = None
    try:
        model = PPO(
            "MlpPolicy",
            env,
            device="cpu",
            seed=args.seed,
            n_steps=512,
            batch_size=128,
            learning_rate=1e-4,
            n_epochs=10,
            target_kl=0.02,
            gamma=0.995,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=dict(
                net_arch=dict(pi=[128, 128], vf=[128, 128]), activation_fn=torch.nn.Tanh
            ),
        )

        model.b1_action_mode = "absolute"
        model.b1_speed_settings = speed_settings("fixed")
        callback = TrainingDiagnostics(out, args.dev_count, args.interval)
        (out / "config.json").write_text(json.dumps(vars(args), indent=2))

        model.learn(total_timesteps=args.steps, callback=callback)
    finally:
        if callback is not None:
            callback.dev.close()
        env.close()


if __name__ == "__main__":
    main()
