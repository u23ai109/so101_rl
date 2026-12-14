"""B1 deterministic episodes and paired speed-controller metrics."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from envs.reaching_env import SO101ReachingEnv, TORQUE_FINAL, STRICT_RADIUS

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ROOT / "results/workspace/workspace_eval.npz"
OUTPUT = ROOT / "results/b1/final_v4"
SEEDS = (7, 42, 123)
MODES = ("fixed", "adaptive_11mm")
RESET_BASE = 880000
COUNT = 500


def source(seed):
    return ROOT / f"results/b1/b1_v4_absolute_seed{seed}"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


# --- TIME TO FIRST ENTRY ---
class TimedReach(SO101ReachingEnv):
    """The parent reads the measured site at reset and after each 2 ms step."""

    def reset(self, **kwargs):
        self.first_entry = None
        return super().reset(**kwargs)

    def _reference_tcp(self):
        tip = super()._reference_tcp()
        if self.first_entry is None:
            error = tip - self.goal
            if error @ error <= STRICT_RADIUS**2:
                self.first_entry = float(self.data.time)
        return tip


def environment(mode):
    return TimedReach(workspace_path=TARGETS, speed_mode=mode, fixed_torque_weight=TORQUE_FINAL)


def initialize(checkpoint):
    global policy, sims
    torch.set_num_threads(1)
    policy = PPO.load(checkpoint, device="cpu")
    sims = {mode: environment(mode) for mode in MODES}


# --- ONE REACHING EPISODE ---
def episode(task):
    mode, index = task
    sim = sims[mode]
    reset_seed = RESET_BASE + index
    obs, initial = sim.reset(seed=reset_seed, options={"goal_index": index})
    total_change = 0.0
    rate_change = 0.0

    while True:
        action, _ = policy.predict(obs, deterministic=True)
        obs, _, term, trunc, info = sim.step(action)
        if sim.step_count > 1:
            total_change += info["action_change"]
            rate_change += info["command_rate_change_rad_s"]
        if term or trunc:
            break

    if info["termination_reason"] == "numerical_failure":
        raise RuntimeError(f"Numerical failure at {task}")
    if (sim.first_entry is not None) != (info["min_true_distance_m"] <= STRICT_RADIUS):
        raise RuntimeError(f"Entry timing mismatch at {task}")

    return dict(
        seed=policy.seed,
        mode=mode,
        index=index,
        reset_seed=reset_seed,
        x_m=sim.goal[0],
        y_m=sim.goal[1],
        z_m=sim.goal[2],
        start_mm=1000 * initial["true_distance_m"],
        reason=info["termination_reason"],
        success=int(info["strict_success"]),
        collision=int(info["collision"]),
        entered=int(sim.first_entry is not None),
        first_entry_s=sim.first_entry,
        time_s=info["simulation_time"],
        max_hold_s=info["max_strict_hold_seconds"],
        closest_mm=1000 * info["min_true_distance_m"],
        final_mm=1000 * info["true_distance_m"],
        steps=sim.step_count,
        sum_action_change=total_change,
        sum_rate_change=rate_change,
        contacts=json.dumps(info["contact_pairs"]),
    )


# --- RESULTS ACROSS TARGETS AND SEEDS ---
def summarize(rows):
    successes = [r for r in rows if r["success"]]
    entries = [r for r in rows if r["entered"]]
    transitions = sum(r["steps"] - 1 for r in rows)
    return dict(
        success_pct=100 * len(successes) / len(rows),
        mean_final_mm=np.mean([r["final_mm"] for r in rows]),
        first_entry_s=np.mean([r["first_entry_s"] for r in entries]) if entries else None,
        success_entry_s=np.mean([r["first_entry_s"] for r in successes]) if successes else None,
        completion_s=np.mean([r["time_s"] for r in successes]) if successes else None,
        mean_abs_delta_action=sum(r["sum_action_change"] for r in rows) / transitions,
        mean_abs_delta_rate_rad_s=sum(r["sum_rate_change"] for r in rows) / transitions,
        collision_pct=100 * sum(r["collision"] for r in rows) / len(rows),
    )


def aggregate(out, seeds):
    metrics, paired, distances = [], [], []
    for seed in seeds:
        with (out / f"episodes_{seed}.csv").open() as file:
            rows = list(csv.DictReader(file))
        for r in rows:
            for key in ("success", "collision", "entered", "steps", "index", "reset_seed"):
                r[key] = int(r[key])
            for key in (
                "first_entry_s",
                "time_s",
                "final_mm",
                "sum_action_change",
                "sum_rate_change",
            ):
                r[key] = float(r[key]) if r[key] else None
        groups = {}
        for mode in MODES:
            group = [r for r in rows if r["mode"] == mode]
            if [r["index"] for r in group] != list(range(COUNT)):
                raise ValueError("Incomplete target coverage")
            groups[mode] = group
            metrics.append(
                dict(
                    seed=seed,
                    mode=mode,
                    n=len(group),
                    successes=sum(r["success"] for r in group),
                    entries=sum(r["entered"] for r in group),
                    collisions=sum(r["collision"] for r in group),
                    **summarize(group),
                )
            )
        for low, high in [(0, 300), (300, 500), (500, np.inf)]:
            subset = [r for r in groups["adaptive_11mm"] if low <= float(r["start_mm"]) < high]
            successes = sum(r["success"] for r in subset)
            distances.append(
                dict(
                    seed=seed,
                    min_mm=low,
                    upper_exclusive_mm=high,
                    targets=len(subset),
                    successes=successes,
                    success_pct=100 * successes / len(subset) if subset else None,
                )
            )
        pairs = list(zip(groups["fixed"], groups["adaptive_11mm"]))
        for a, b in pairs:
            if any(a[k] != b[k] for k in ("index", "reset_seed", "start_mm", "x_m", "y_m", "z_m")):
                raise ValueError("Unpaired episodes")
        paired.append(
            dict(
                seed=seed,
                gained=sum(b["success"] > a["success"] for a, b in pairs),
                lost=sum(b["success"] < a["success"] for a, b in pairs),
            )
        )

    write_csv(out / "metrics.csv", metrics)
    write_csv(out / "paired.csv", paired)
    write_csv(out / "initial_distance.csv", distances)

    summary = []
    for mode in MODES:
        values = [r for r in metrics if r["mode"] == mode]
        for key in (
            "success_pct",
            "mean_final_mm",
            "first_entry_s",
            "success_entry_s",
            "completion_s",
            "mean_abs_delta_action",
            "mean_abs_delta_rate_rad_s",
            "collision_pct",
        ):
            data = [r[key] for r in values if r[key] is not None]
            summary.append(
                dict(
                    mode=mode,
                    metric=key,
                    seeds=len(data),
                    mean=np.mean(data) if data else None,
                    sample_sd=np.std(data, ddof=1) if len(data) > 1 else None,
                )
            )
    write_csv(out / "summary.csv", summary)
