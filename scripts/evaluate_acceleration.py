"""Replay the optional command-acceleration ablation after python eval.py --task b2."""

import argparse
from statistics import mean, stdev
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import multiprocessing as mp
import numpy as np
import torch
from stable_baselines3 import PPO

from envs.tracking_env import DT
from scripts.evaluate_b1 import write_csv, ROOT, SEEDS
from scripts.evaluate_b2 import Trace, episode
from scripts.evaluate_robustness import CONDITIONS, checkpoint
from scripts.report_robustness import records, check_batch

OUT = ROOT / "results/acceleration"
KEYS = ("nominal", "high", "combined_3")
CAP = 15


# --- COMMAND ACCELERATION LIMIT ---
class Limited(Trace):
    """Apply a per-joint slew limit to the speed of the issued target, before servo effects."""

    cap = CAP

    def reset(self, **kwargs):
        out = super().reset(**kwargs)
        self.peak = 0.0
        self.overrides = 0
        self.dd = self.cap * DT**2
        if self.cap:
            self.horizon = np.arange(1, int(np.ceil(self.max_delta / self.dd)) + 1)[:, None]
            self.braking = (self.horizon - 1) * self.dd / 2
        return out

    def step(self, action):
        self.old = self.command.copy()
        self.prev = self.previous_step.copy()
        return super().step(action)

    def _servo_target(self, command):
        if self.cap:
            # Reserve enough room to decelerate inside the joint limits.
            def stop(distance):
                return np.min(distance / self.horizon + self.braking, axis=0)

            low = np.maximum(self.prev - self.dd, -stop(self.old - self.low))
            high = np.minimum(self.prev + self.dd, stop(self.high - self.old))
            low = np.maximum(low, -self.max_delta)
            high = np.minimum(high, self.max_delta)
            requested = command - self.old
            change = np.clip(requested, low, high)
            # Never worsen a pre-existing tracking guard violation. Log any exception.
            relative = self.data.qpos[self.arm_qids] - self.old
            change = np.clip(
                change,
                np.minimum(requested, relative - self.max_tracking_error),
                np.maximum(requested, relative + self.max_tracking_error),
            )
            safe = np.clip(self.old + change, self.low, self.high)
            self.command = safe
            self.previous_step = self.command - self.old
            self.command_rate_change = float(np.mean(np.abs(self.previous_step - self.prev)) / DT)
        peak = np.max(np.abs(self.previous_step - self.prev)) / DT**2
        self.peak = max(self.peak, peak)
        self.overrides += int(self.cap > 0 and peak > self.cap + 1e-7)
        if np.max(abs(self.previous_step)) > self.max_delta + 1e-10:
            raise ValueError("speed limit exceeded")
        return super()._servo_target(self.command)


# --- LIMITED CONTROLLER REPLAY ---
def init(seed):
    global agent, sim
    torch.set_num_threads(1)
    agent = PPO.load(checkpoint("final", seed), device="cpu")
    if agent.seed != seed:
        raise ValueError("Unexpected policy seed")
    sim = Limited("comparison")
    sim.velocity_penalty = True


def limited_case(job):
    row = episode(job, sim, agent, [], CONDITIONS)
    return dict(**row, peak_rad_s2=sim.peak, exceptions=sim.overrides)


def summarize(rows):
    complete = [r for r in rows if int(r["completed"])]
    data = dict(
        n=len(rows),
        completed=len(complete),
        missed=sum(1 - int(r["initial_reach"]) for r in rows),
        collisions=sum(int(r["collision"]) for r in rows),
        over_50=sum(float(r["error_mm"]) > 50 for r in complete),
        worst_mean_mm=max(float(r["error_mm"]) for r in complete),
        worst_peak_mm=max(float(r["peak_mm"]) for r in complete),
    )
    for k in (
        "error_mm",
        "tip_accel",
        "length_ratio",
        "within20_pct",
        "within10_pct",
        "peak_mm",
        "cmd_rate_change",
        "pan_full_flip_pct",
        "approach_s",
    ):
        data[k] = mean(
            float(r[k])
            for r in (rows if k in ("within20_pct", "within10_pct", "approach_s") else complete)
        )
    return data


# --- PAIRED COMPARISON ---
def evaluate(workers):
    OUT.mkdir(exist_ok=True, parents=True)
    per_seed = []
    combined = []
    pair_rows = []
    base = ROOT / "results/evaluation/episodes"
    cases = {}
    matched = {}

    for seed in SEEDS:
        with mp.get_context("spawn").Pool(workers, initializer=init, initargs=(seed,)) as pool:
            for key in KEYS:
                baseline = base / f"final_{seed}_{key}.csv"
                if not baseline.is_file():
                    raise FileNotFoundError("Run python eval.py --task b2 first")
                original = records(baseline)
                check_batch(original, "final", seed, key, 200, matched)
                limited = pool.map(limited_case, [(key, i) for i in range(200)], chunksize=2)
                if any(
                    int(a["reset_seed"]) != b["reset_seed"]
                    for a, b in zip(original, limited, strict=True)
                ):
                    raise ValueError("Mismatched reset seeds")
                cases[seed, key] = [original, limited]
                print("Evaluated", seed, key, flush=True)

    for key in KEYS:
        for seed in SEEDS:
            pair = cases[seed, key]
            for controller, rows in zip(("original", "limited"), pair):
                per_seed.append(
                    dict(setting=key, seed=seed, controller=controller, **summarize(rows))
                )
            a, b = pair
            paired = [(i, j) for i, j in zip(a, b) if int(i["completed"]) and int(j["completed"])]
            differences = [float(j["error_mm"]) - float(i["error_mm"]) for i, j in paired]
            row = dict(
                setting=key,
                seed=seed,
                completed_pairs=len(paired),
                error_lower=sum(x < 0 for x in differences),
                error_delta_mm=mean(differences),
                median_delta_mm=float(np.median(differences)),
                worst_delta_mm=max(differences),
                tip_accel_lower=sum(
                    float(j["tip_accel"]) < float(i["tip_accel"]) for i, j in paired
                ),
                new_misses=sum(
                    int(i["initial_reach"]) and not int(j["initial_reach"]) for i, j in zip(a, b)
                ),
                recovered=sum(
                    not int(i["initial_reach"]) and int(j["initial_reach"]) for i, j in zip(a, b)
                ),
                overrides=sum(int(r["exceptions"]) for r in b),
                max_command_accel=max(float(r["peak_rad_s2"]) for r in b),
            )
            pair_rows.append(row)
        for controller in ("original", "limited"):
            subset = [r for r in per_seed if r["setting"] == key and r["controller"] == controller]
            m = dict(setting=key, controller=controller)
            for k in (
                "error_mm",
                "tip_accel",
                "length_ratio",
                "within20_pct",
                "within10_pct",
                "peak_mm",
                "pan_full_flip_pct",
                "cmd_rate_change",
            ):
                values = [r[k] for r in subset]
                m[k] = mean(values)
                m[k + "_sd"] = stdev(values)
            for k in ("n", "completed", "missed", "collisions", "over_50"):
                m[k] = sum(r[k] for r in subset)
            combined.append(m)
            print(
                key,
                controller,
                *(
                    f"{m[k]:.3f}"
                    for k in (
                        "error_mm",
                        "tip_accel",
                        "length_ratio",
                        "within20_pct",
                        "missed",
                        "collisions",
                        "over_50",
                    )
                ),
            )

    write_csv(OUT / "per_seed.csv", per_seed)
    write_csv(OUT / "summary.csv", combined)
    write_csv(OUT / "paired.csv", pair_rows)
    return combined, per_seed


def plot(summary, seeds):
    navy, orange, teal = "#162F48", "#B95822", "#02766F"
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.8))
    fig.subplots_adjust(left=0.063, right=0.979, top=0.72, bottom=0.31, wspace=0.32)
    fig.text(
        0.04,
        0.905,
        "SO-101   /   Commanded acceleration and tracking",
        fontsize=19,
        color=navy,
        weight="bold",
    )
    fig.text(
        0.04,
        0.835,
        "Seeds 7, 42 and 123    •    200 matched paths per condition"
        "    •    Markers show individual seed results",
        fontsize=11,
        color="#4E677E",
    )
    for ax, (field, title) in zip(
        axes,
        [
            ("tip_accel", "Tip RMS acceleration (m/s²)"),
            ("error_mm", "Mean 3D error (mm)"),
            ("within20_pct", "Time within 20 mm (%)"),
        ],
    ):
        x = np.arange(3)
        for i, (control, color, label) in enumerate(
            [("original", orange, "Original"), ("limited", teal, "15 rad/s² limit")]
        ):
            xx = x + (0.19 if i else -0.19)
            ax.bar(
                xx,
                [r[field] for r in summary if r["controller"] == control],
                color=color,
                width=0.34,
                label=label,
                zorder=2,
            )
            for j, s in enumerate(SEEDS):
                ax.scatter(
                    xx + (j - 1) * 0.059,
                    [r[field] for r in seeds if r["controller"] == control and r["seed"] == s],
                    color=navy,
                    edgecolor="white",
                    linewidth=0.7,
                    s=24,
                    zorder=3,
                )
        ax.set_title(title, fontsize=12, color=navy, weight="bold", pad=14, loc="left")
        ax.set_xticks(x, ["Nominal", "High", "High + PD"])
        ax.set_ylim(bottom=0)
        ax.margins(y=0.12)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=navy, labelsize=10)
        ax.grid(axis="y", color="#E1E8ED")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.13),
    )
    fig.text(
        0.5,
        0.076,
        "High uses 60 ms delay and ±0.75° backlash. "
        "High + PD adds independently sampled gain variation of up to ±30%.",
        fontsize=10,
        ha="center",
        color=navy,
    )
    fig.savefig(OUT / "comparison.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    plot(*evaluate(parser.parse_args().workers))
