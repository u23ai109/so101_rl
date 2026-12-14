"""Repeat the B2 nominal transfer and commanded-velocity experiment for B1 seeds."""

import argparse
from functools import partial
from dataclasses import asdict
import io
import json
import multiprocessing as mp
from time import monotonic

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from envs.tracking_env import BANK, TrackingEnv, paths
from scripts.evaluate_b1 import digest as sha, write_csv
from scripts.evaluate_b2 import summarize
from scripts.checkpoints import SEEDS, ROOT, initial, nominal, final, control
from stable_baselines3.common.monitor import Monitor
from scripts import train_b2_dr as dr

# --- NOMINAL AND RANDOMIZED TRAINING STEPS ---
SPLIT = 301056
TOTAL = 1001472
EXTRA = 202752


def make_env():
    return Monitor(TrackingEnv())


def score(metrics):
    return (
        -metrics["finished"],
        metrics["collisions"],
        metrics["error_mm"] if metrics["finished"] else np.inf,
    )


def replace_file(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def save_json(p, data):
    replace_file(p, json.dumps(data, indent=2).encode())


# --- TRANSFER FROM B1 TO B2 ---
def transfer(model, seed):
    old = PPO.load(initial(seed), device="cpu")
    if old.seed != seed or old.observation_space.shape != (29,):
        raise ValueError("Incorrect B1 source")

    source_weights = old.policy.state_dict()
    weights = model.policy.state_dict()
    for key, value in weights.items():
        if key in ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"):
            value.zero_()
            value[:, :29].copy_(source_weights[key])
        elif key == "log_std":
            value.fill_(np.log(0.10))
        else:
            value.copy_(source_weights[key])
    model.policy.load_state_dict(weights)

    # --- VERIFY THE INITIAL B1 ACTIONS ---
    with TrackingEnv("dev") as sim:
        for i in range(len(sim.paths)):
            obs, _ = sim.reset(seed=920000 + i, options={"path_index": i})
            obs[-3:] = [0.2, -0.5, 0.4]
            a, _ = old.predict(obs[:29], deterministic=True)
            b, _ = model.predict(obs, deterministic=True)
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=3e-6)

    model.set_random_seed(seed)
    print(seed, "B1 transfer verified on all development poses", flush=True)


def snapshot(model):
    f = io.BytesIO()
    model.save(f)
    return f.getvalue()


# --- DEVELOPMENT EVALUATION ---
class Development(BaseCallback):
    """Queue immutable policies for scoring. Apply results in training order."""

    def __init__(self, pool, seed, start=0, randomize=True):
        super().__init__()
        self.seed = seed
        self.pool = pool
        self.start = start
        self.dest = nominal(seed)
        if start:
            self.dest = final(seed) if randomize else control(seed)
        self.every = dr.INTERVAL if start else 50000
        self.next_check = self.every
        self.pending = []
        self.records = []
        self.details = []
        self.best = None
        self.counts = np.zeros(len(dr.GRID), dtype=int)

    def _on_training_start(self):
        if self.start:
            self.enqueue()

    def _on_step(self):
        if self.start:
            for done, info in zip(self.locals["dones"], self.locals["infos"]):
                if done:
                    self.counts[info["domain_id"]] += 1
        return True

    def _on_rollout_start(self):
        self.collect()
        if self.num_timesteps - self.start >= self.next_check:
            self.enqueue()

    def _on_training_end(self):
        self.enqueue()

    def enqueue(self):
        step = self.num_timesteps - self.start
        if step >= self.next_check:
            self.next_check += self.every
        data = snapshot(self.model)
        settings = list(dr.DEV) if self.start else ["nominal"]

        # dev_episode caches using the first element, which must distinguish stages.
        jobs = [
            ((self.seed, self.start, step), data, key, i)
            for key in settings
            for i in range(len(paths("dev")))
        ]
        result = self.pool.map_async(dr.dev_episode, jobs, chunksize=2)
        self.pending.append((step, data, result, self.counts.copy()))
        print(self.seed, "queued", self.dest.name, step, flush=True)

    def collect(self, wait=False):
        while self.pending and (wait or self.pending[0][2].ready()):
            step, data, result, counts = self.pending.pop(0)
            rows = result.get()
            m = summarize(rows)
            if self.start:
                parts = {k: summarize([r for r in rows if r["setting"] == k]) for k in dr.DEV}
                if step == 0:
                    ref = json.loads((nominal(self.seed) / "best_development.json").read_text())
                    if not np.isclose(
                        parts["nominal"]["error_mm"], ref["error_mm"], atol=1e-8, rtol=0
                    ):
                        raise RuntimeError("Nominal replay mismatch")
                keep = step == EXTRA
                record = dict(
                    added=step,
                    total=self.start + step,
                    **m,
                    **{k + "_mm": v["error_mm"] for k, v in parts.items()},
                    episodes=int(counts.sum()),
                    nominal_episodes=int(counts[0]),
                    selected=int(keep),
                )
                filename = "matched_budget"
                write_csv(
                    self.dest / "training_domains.csv",
                    [dict(**asdict(e), completed_episodes=int(n)) for e, n in zip(dr.GRID, counts)],
                )
            else:
                record = dict(steps=step, **m)
                keep = self.best is None or score(m) < self.best
                if keep:
                    self.best = score(m)
                filename = "best_development"
            if keep:
                replace_file(self.dest / (filename + ".zip"), data)
                save_json(self.dest / (filename + ".json"), record)
            self.records.append(record)
            self.details.extend(dict(step=step, **r) for r in rows)
            write_csv(self.dest / "development.csv", self.records)
            write_csv(self.dest / "development_episodes.csv", self.details)
            print(
                self.seed,
                self.dest.name,
                step,
                m["finished"],
                "finished, error",
                m["error_mm"],
                "saved" if keep else "",
                flush=True,
            )


# --- TRAINING FOR ONE SEED ---
def run(seed):
    folder = ROOT / f"seed_{seed}"
    if (folder / "config.json").exists() or list(folder.glob("*/*.zip")):
        raise ValueError(f"Existing results in {folder}. Use a clean copy to retrain.")
    for p in (nominal(seed), final(seed)):
        p.mkdir(parents=True, exist_ok=True)

    start_time = monotonic()
    config = dict(
        seed=seed,
        b1_sha256=sha(initial(seed)),
        bank_sha256=sha(BANK),
        nominal_total=TOTAL,
        restart=SPLIT,
        restart_seed=seed + SPLIT,
        additional=EXTRA,
        workers=6,
        rollout=512,
        lr=3e-5,
        weight=0.05,
        selection="Best nominal by completion, collisions, mean error. Fixed extra budget for DR.",
    )
    save_json(folder / "config.json", config)

    with mp.get_context("spawn").Pool(3, initializer=dr.init_eval) as pool:
        # --- NOMINAL TRACKING ---
        vec = SubprocVecEnv([make_env] * 6, start_method="spawn")
        try:
            model = PPO(
                "MlpPolicy",
                vec,
                n_steps=512,
                batch_size=128,
                n_epochs=5,
                gamma=0.99,
                gae_lambda=0.95,
                learning_rate=3e-5,
                target_kl=0.015,
                device="cpu",
                seed=seed,
                policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
            )

            transfer(model, seed)
            cb = Development(pool, seed)
            model.learn(SPLIT, callback=cb)

            # Match the seed 42 restart, including the optimizer, fresh resets and new stream.
            model = PPO.load(io.BytesIO(snapshot(model)), env=vec, device="cpu", force_reset=True)
            assert model.num_timesteps == SPLIT and model.policy.optimizer.state
            model.set_random_seed(seed + SPLIT)
            model.learn(TOTAL - SPLIT, callback=cb, reset_num_timesteps=False)
            cb.collect(wait=True)
            assert model.num_timesteps == TOTAL and len(cb.records) == 20
        finally:
            vec.close()

        fine_tune(pool, seed, config, folder, start_time, randomize=True)


# --- MATCHED FINE-TUNING WITH AND WITHOUT SERVO RANDOMIZATION ---
def fine_tune(pool, seed, config, folder, start_time, *, randomize):
    best = nominal(seed) / "best_development.zip"
    make_env_fn = partial(dr.make_env, velocity_penalty=True, randomize=randomize)
    vec = SubprocVecEnv([make_env_fn] * 6, start_method="spawn")
    try:
        # Older checkpoints can contain an absolute TensorBoard path from the training host.
        model = PPO.load(best, env=vec, device="cpu", force_reset=True, tensorboard_log=None)
        step = model.num_timesteps
        assert model.seed == seed and model.policy.optimizer.state
        assert model.n_steps == 512 and model.n_envs == 6
        model.set_random_seed(seed + step)
        config.update(
            nominal_step=step,
            nominal_sha256=sha(best),
            dr_seed=seed + step,
            randomize=randomize,
            nominal_probability=dr.NOMINAL_PROB if randomize else 1.0,
        )
        save_json(folder / "config.json", config)

        cb = Development(pool, seed, step, randomize=randomize)
        model.learn(EXTRA, callback=cb, reset_num_timesteps=False)
        cb.collect(wait=True)
        assert len(cb.records) == 3 and model.num_timesteps == step + EXTRA
        if not randomize and (cb.counts[0] == 0 or cb.counts[1:].any()):
            raise RuntimeError("Unexpected control episode domains")

        config.update(
            final_steps=model.num_timesteps,
            model_sha256=sha(cb.dest / "matched_budget.zip"),
            wall_seconds=monotonic() - start_time,
        )
        save_json(folder / "config.json", config)
        print("Finished seed", seed, config, flush=True)
    finally:
        vec.close()


def run_control(seed):
    """Repeat just the final PPO stage with nominal servos on every training reset."""
    start_time = monotonic()
    source = nominal(seed) / "best_development.zip"
    folder = control(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Existing control run in {folder}. Use a new copy to retrain.")

    # The original seed 42 run stored its metadata next to the policy.
    meta = final(seed) / "config.json"
    if not meta.exists():
        meta = final(seed).parent / "config.json"
    ref = json.loads(meta.read_text())
    steps = json.loads((nominal(seed) / "best_development.json").read_text())["steps"]
    expected = (sha(source), sha(BANK), steps, seed + steps, EXTRA, 6, 512, 3e-5, 0.05)
    actual = (
        ref.get("nominal_sha256", ref.get("source_sha256")),
        ref["bank_sha256"],
        ref.get("nominal_step", ref.get("source_steps")),
        ref.get("dr_seed", ref["seed"]),
        ref.get("additional", ref.get("actual_extra")),
        ref.get("workers", ref.get("envs")),
        ref["rollout"],
        ref.get("lr", ref.get("learning_rate")),
        ref["weight"],
    )
    if actual != expected or not (final(seed) / "matched_budget.zip").is_file():
        raise ValueError(
            f"Randomized run does not match the selected starting conditions: {actual}"
        )

    folder.mkdir(parents=True, exist_ok=True)
    config = dict(
        seed=seed,
        bank_sha256=sha(BANK),
        additional=EXTRA,
        workers=6,
        rollout=512,
        lr=3e-5,
        weight=0.05,
        randomized_sha256=sha(final(seed) / "matched_budget.zip"),
    )
    with mp.get_context("spawn").Pool(3, initializer=dr.init_eval) as pool:
        fine_tune(pool, seed, config, folder, start_time, randomize=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument(
        "--control",
        action="store_true",
        help="Repeat fine-tuning from existing nominal checkpoints without randomization",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        if args.control:
            run_control(seed)
        else:
            run(seed)
