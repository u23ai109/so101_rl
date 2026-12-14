"""Rebuild both figures using each seed's development evaluations."""

import csv
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.evaluate_b1 import OUTPUT, source, SEEDS
from scripts.checkpoints import ROOT, nominal, final, control

INK = "#172D43"
TEAL = "#00796F"
ORANGE = "#BC4A18"
BLUE = "#325EBD"


def read_csv(path):
    with path.open() as file:
        return list(csv.DictReader(file))


# --- B1 REACHING ---
def reaching_curves():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6))
    fields = [
        ("success_rate", "Held for 0.5 s (%)", 100),
        ("physics_ever_within_10mm_rate", "Entered 10 mm (%)", 100),
        ("mean_final_error_mm", "Mean final distance (mm)", 1),
        ("mean_return", "Mean episode return", 1),
    ]
    for seed, color in zip(SEEDS, [TEAL, BLUE, ORANGE]):
        rows = read_csv(source(seed) / "development_metrics.csv")
        x = [int(r["timesteps"]) / 1e6 for r in rows]
        best = max(rows, key=lambda r: (float(r["success_rate"]), -float(r["mean_final_error_mm"])))
        for ax, (key, label, multiplier) in zip(axes.flat, fields):
            ax.plot(
                x,
                [multiplier * float(r[key]) for r in rows],
                color=color,
                lw=1.8,
                label=f"Seed {seed}",
            )
            if key == "success_rate":
                ax.scatter(
                    int(best["timesteps"]) / 1e6,
                    multiplier * float(best[key]),
                    s=70,
                    color=color,
                    edgecolors="white",
                    zorder=5,
                )
            ax.set_title(label, loc="left", fontsize=11, color=INK, weight="bold")
            ax.set_xlim(0, 2.05)
            ax.set_xticks([0, 0.5, 1, 1.5, 2])
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#AFC3CE")
            ax.tick_params(length=0, pad=6, labelsize=9, colors=INK)
            ax.grid(axis="y", color="#DFE8EA")
    for ax in axes[1]:
        ax.set_xlabel("PPO transitions (millions)", color=INK, labelpad=7)
    fig.text(0.065, 0.946, "SO-101   /   B1 learning curves", size=18, color=INK, weight="bold")
    fig.text(
        0.065,
        0.90,
        "32 development targets at fixed speed. Dots mark selected checkpoints.",
        color=INK,
        size=10,
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=3,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.97, 0.986),
    )
    fig.subplots_adjust(left=0.07, right=0.965, bottom=0.11, top=0.815, hspace=0.46, wspace=0.18)
    fig.savefig(OUTPUT / "learning_curves.png", dpi=180)
    plt.close(fig)


# --- B2 TRACKING ---
COLORS = {7: "#14668B", 42: "#C55A20", 123: "#00816E"}
NAVY = "#162F48"


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=NAVY, weight="bold", pad=12)
    ax.grid(axis="y", color="#DFE7EC")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=NAVY, length=0, pad=6)


def tracking_curves(training):
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(14, 5.7), gridspec_kw={"width_ratios": [1.55, 1, 1]}
    )
    fig.subplots_adjust(top=0.745, bottom=0.245, left=0.063, right=0.973, wspace=0.19)
    fig.text(
        0.04,
        0.915,
        "SO-101   /   Learning to track across three training seeds",
        color=NAVY,
        weight="bold",
        fontsize=18,
    )
    fig.text(
        0.04,
        0.846,
        "Mean 3D tracking error in mm    •    Development paths only    •    Lower is better",
        color="#466075",
        fontsize=11,
    )
    for seed in SEEDS:
        for stage, ax in (("nominal", a), ("control", b), ("randomized", c)):
            points = [r for r in training if r["stage"] == stage and r["seed"] == seed]
            x = np.array([r["step"] for r in points]) / 1000
            y = np.array([float(r["error_mm"]) for r in points])
            ax.plot(x, y, marker="o", ms=4.5, lw=2, color=COLORS[seed], label=f"Seed {seed}")
            selected = np.array([bool(r["selected"]) for r in points])
            ax.scatter(
                x[selected],
                y[selected],
                s=120,
                color=COLORS[seed],
                marker="D",
                edgecolors="white",
                lw=1.2,
                zorder=5,
            )
    style(a, "Nominal transfer   /   16 paths")
    style(b, "Control   /   48 replays")
    style(c, "Randomized   /   48 replays")
    low, high = zip(b.get_ylim(), c.get_ylim())
    c.sharey(b)
    b.set_ylim(min(low), max(high))
    a.set_xlabel("Nominal PPO steps (thousands)", labelpad=8)
    for ax in (b, c):
        ax.set_xlabel("Additional PPO steps (thousands)", labelpad=8)
        ax.set_xticks([0, 101.376, 202.752], ["0", "101", "203"])
    fig.legend(
        *a.get_legend_handles_labels(),
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.053),
    )
    fig.text(
        0.5,
        0.033,
        "Diamonds mark each selected nominal checkpoint "
        "and both fixed 202,752-step endpoints. Each branch uses the same 16 paths under three servo settings.",
        ha="center",
        fontsize=10,
        color=NAVY,
    )
    fig.savefig(ROOT / "learning_curves.png", dpi=175)
    plt.close(fig)


def main():
    reaching_curves()
    training = []
    for seed in SEEDS:
        step = json.loads((nominal(seed) / "best_development.json").read_text())["steps"]
        for stage, path, field in (
            ("nominal", nominal(seed), "steps"),
            ("randomized", final(seed), "added"),
            ("control", control(seed), "added"),
        ):
            records = read_csv(path / "development.csv")
            for row in records:
                keep = int(row[field]) == step if stage == "nominal" else row is records[-1]
                training.append(
                    dict(
                        seed=seed,
                        stage=stage,
                        step=int(row[field]),
                        selected=keep,
                        error_mm=float(row["error_mm"]),
                    )
                )
    tracking_curves(training)


if __name__ == "__main__":
    main()
