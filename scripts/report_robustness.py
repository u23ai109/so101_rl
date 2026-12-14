"""Reduce matched B1 and B2 replays, retaining failed approaches and collisions."""

import csv
import json
from collections import defaultdict

import numpy as np
from scripts.evaluate_robustness import (
    OUT,
    SEEDS,
    LEVELS,
    COMBINED,
    CONDITIONS,
    b1,
    groups,
    label,
    atomic_json,
)
from scripts.evaluate_b2 import summarize_tracking


def records(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def average(rows, keys):
    stats = {}
    for key in keys:
        vals = [float(row[key]) for row in rows if row[key] is not None]
        if len(vals) != len(SEEDS) or not np.isfinite(vals).all():
            raise ValueError(f"Incomplete seed coverage for {key}")
        stats[key] = float(np.mean(vals))
        stats[key + "_sd"] = float(np.std(vals, ddof=1))
    return stats


# --- B1 REACHING ---
def b1_report(folder):
    dest = OUT / "b1"
    dest.mkdir(exist_ok=True)
    for seed in SEEDS:
        rows = []
        for mode in b1.MODES:
            batch = records(folder / (label("reach", seed, mode) + ".csv"))
            if len(batch) != 500 or any(
                (r["mode"], int(r["seed"]), int(r["index"]), int(r["reset_seed"]))
                != (mode, seed, i, b1.RESET_BASE + i)
                for i, r in enumerate(batch)
            ):
                raise ValueError("B1 replay mismatch")
            rows.extend(batch)
        b1.write_csv(dest / f"episodes_{seed}.csv", rows)
    b1.aggregate(dest, SEEDS)
    summary = records(dest / "summary.csv")
    for r in summary:
        if r["metric"] in ("success_pct", "mean_final_mm"):
            print(
                f"B1 {r['mode']} {r['metric']}  {float(r['mean']):.2f} "
                f"± {float(r['sample_sd']):.2f}"
            )
    return summary


# --- B2 PAIRED COMPARISONS ---
def paired(treatment, reference):
    delta = []
    for a, b in zip(treatment, reference, strict=True):
        if any(
            a[k] != b[k]
            for k in ("index", "reset_seed", "shape", "period_s", "radius_mm", "planned_steps")
        ):
            raise ValueError("Unpaired replay")
        if int(a["completed"]) and int(b["completed"]):
            delta.append(float(a["error_mm"]) - float(b["error_mm"]))
    if not delta:
        raise ValueError("No completed pairs")
    return dict(
        pairs=len(delta),
        delta_mm=float(np.mean(delta)),
        median_delta_mm=float(np.median(delta)),
        better=int(np.sum(np.array(delta) < -1e-8)),
        worse=int(np.sum(np.array(delta) > 1e-8)),
        worse_5mm=int(np.sum(np.array(delta) > 5)),
        better_5mm=int(np.sum(np.array(delta) < -5)),
        worst_increase_mm=max(delta),
    )


def check_batch(rows, kind, seed, key, count, matched):
    if len(rows) != count:
        raise ValueError(f"Expected {count} observations for {key}")
    start = 200 if key == "fresh" else 0
    for i, r in enumerate(rows, start):
        if (r["policy"], int(r["seed"]), r["setting"], int(r["index"]), int(r["reset_seed"])) != (
            kind,
            seed,
            key,
            i,
            920000 + i,
        ):
            raise ValueError("Wrong condition, seed or index")
        if int(r["completed"]) and (
            r["planned_steps"] != r["tracking_steps"] or not np.isfinite(float(r["error_mm"]))
        ):
            raise ValueError("Invalid tracking duration or error")
        if key != "fresh":
            effect = CONDITIONS[key]
            if (int(r["delay_steps"]), float(r["backlash_deg"]), float(r["gain_fraction"])) != (
                effect.delay_steps,
                effect.backlash_deg,
                effect.gain_fraction,
            ):
                raise ValueError("Servo settings do not match label")
        params = tuple(
            r[k]
            for k in (
                "shape",
                "period_s",
                "radius_mm",
                "planned_steps",
                "delay_steps",
                "backlash_deg",
                "gain_fraction",
                "kp_factors",
                "kd_factors",
            )
        )
        if matched.setdefault((key, i), params) != params:
            raise ValueError(f"Mismatched perturbation for {key} path {i}")


METRICS = (
    "error_mm",
    "median_error_mm",
    "p95_error_mm",
    "within10_pct",
    "within20_pct",
    "missed_approach",
    "finished",
    "collisions",
    "over50",
    "tip_accel",
    "length_ratio",
    "full_flip_pct",
    "pan_full_flip_pct",
)


# --- B2 TRACKING ---
def b2_report(folder):
    dest = OUT / "b2"
    dest.mkdir(exist_ok=True)
    cases, matched = {}, {}
    measurements = []
    by_policy = defaultdict(list)
    for kind, seed, key, count in groups("b2"):
        rows = records(folder / (label(kind, seed, key) + ".csv"))
        check_batch(rows, kind, seed, key, count, matched)
        cases[kind, seed, key] = rows
        m = dict(policy=kind, **summarize_tracking(seed, key, rows))
        measurements.append(m)
        by_policy[kind, key].append(m)

    b1.write_csv(dest / "per_seed.csv", measurements)
    results = []
    stats = {}
    for (kind, key), values in by_policy.items():
        summary = dict(
            policy=kind,
            setting=key,
            n_per_seed=values[0]["n"],
            seeds=len(values),
            **average(values, METRICS),
        )
        stats[kind, key] = summary
        results.append(summary)
        print(f"B2 {kind:6} {key:11}  {summary['error_mm']:.2f} ± {summary['error_mm_sd']:.2f} mm")
    b1.write_csv(dest / "summary.csv", results)

    pairs, summary_pairs = [], []
    for level, key in enumerate(COMBINED):
        contrasts = [("final_minus_before", "final", key, "before", key)]
        if level:
            contrasts.extend(
                [
                    ("gain_effect", "final", key, "final", LEVELS[level]),
                    ("before_rise", "before", key, "before", "nominal"),
                    ("final_rise", "final", key, "final", "nominal"),
                ]
            )
        for name, kind_a, key_a, kind_b, key_b in contrasts:
            batch = []
            for seed in SEEDS:
                result = paired(cases[kind_a, seed, key_a], cases[kind_b, seed, key_b])
                row = dict(comparison=name, setting=key, seed=seed, **result)
                pairs.append(row)
                batch.append(row)
            summary_pairs.append(
                dict(
                    comparison=name,
                    setting=key,
                    **average(
                        batch,
                        (
                            "delta_mm",
                            "median_delta_mm",
                            "pairs",
                            "better",
                            "worse",
                            "worse_5mm",
                            "better_5mm",
                        ),
                    ),
                )
            )

    b1.write_csv(dest / "paired.csv", pairs)
    b1.write_csv(dest / "changes.csv", summary_pairs)
    chart(stats, measurements, dest)
    print(
        "B2 collisions",
        sum(m["collisions"] for m in measurements),
        "out of",
        sum(m["n"] for m in measurements),
    )
    return results


# --- MATCHED DOMAIN RANDOMIZATION ABLATION ---
def ablation_report(folder):
    """Compare fixed-budget endpoints. One observation per seed feeds each SD."""
    dest = OUT / "ablation"
    dest.mkdir(exist_ok=True)
    matched = {}
    cases = {}
    metrics = {}
    for kind, seed, key, count in groups("ablation"):
        rows = records(folder / (label(kind, seed, key) + ".csv"))
        check_batch(rows, kind, seed, key, count, matched)
        cases[kind, seed, key] = rows
        metrics[kind, seed, key] = dict(policy=kind, **summarize_tracking(seed, key, rows))

    by_seed = []
    by_path = []
    summary = []
    for key in COMBINED:
        block = []
        for seed in SEEDS:
            dr = cases["final", seed, key]
            control = cases["control", seed, key]
            difference = paired(dr, control)
            base_dr = cases["final", seed, "nominal"]
            base_control = cases["control", seed, "nominal"]

            # A change in degradation needs the same path to finish in all four cells.
            growth = []
            for a, b, c, d in zip(dr, control, base_dr, base_control, strict=True):
                both_finished = int(a["completed"]) and int(b["completed"])
                by_path.append(
                    dict(
                        setting=key,
                        seed=seed,
                        index=a["index"],
                        reset_seed=a["reset_seed"],
                        shape=a["shape"],
                        period_s=a["period_s"],
                        radius_mm=a["radius_mm"],
                        control_start=b["initial_reach"],
                        dr_start=a["initial_reach"],
                        control_outcome=b["reason"],
                        dr_outcome=a["reason"],
                        control_mm=b["error_mm"] if int(b["completed"]) else None,
                        dr_mm=a["error_mm"] if int(a["completed"]) else None,
                        delta_mm=float(a["error_mm"]) - float(b["error_mm"])
                        if both_finished
                        else None,
                    )
                )
                if both_finished and int(c["completed"]) and int(d["completed"]):
                    growth.append(
                        (
                            float(a["error_mm"]) - float(c["error_mm"]),
                            float(b["error_mm"]) - float(d["error_mm"]),
                        )
                    )
            if not growth:
                raise ValueError("No paths completed under both policies and conditions")
            dr_rise, control_rise = np.mean(growth, axis=0)
            block.append(
                dict(
                    setting=key,
                    seed=seed,
                    control_mm=metrics["control", seed, key]["error_mm"],
                    dr_mm=metrics["final", seed, key]["error_mm"],
                    **difference,
                    rise_pairs=len(growth),
                    control_rise_mm=float(control_rise),
                    dr_rise_mm=float(dr_rise),
                    rise_delta_mm=float(dr_rise - control_rise),
                )
            )

        by_seed.extend(block)
        result = dict(
            setting=key,
            seeds=len(block),
            paired_episodes=sum(r["pairs"] for r in block),
            **average(
                block,
                (
                    "control_mm",
                    "dr_mm",
                    "delta_mm",
                    "control_rise_mm",
                    "dr_rise_mm",
                    "rise_delta_mm",
                ),
            ),
        )
        summary.append(result)
        print(
            f"{key:12}  DR minus control  {result['delta_mm']:+.3f} ± "
            f"{result['delta_mm_sd']:.3f} mm"
        )

    b1.write_csv(dest / "per_seed.csv", list(metrics.values()))
    b1.write_csv(dest / "paired.csv", by_seed)
    b1.write_csv(dest / "path_errors.csv", by_path)
    b1.write_csv(dest / "summary.csv", summary)
    ablation_chart(summary, by_seed, dest)
    return summary


def ablation_chart(summary, by_seed, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    navy, teal, rust = "#142F47", "#007567", "#B4531D"
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 6.2))
    fig.subplots_adjust(left=0.075, right=0.97, top=0.74, bottom=0.28, wspace=0.24)
    fig.text(
        0.04,
        0.91,
        "SO-101   /   Does servo randomization improve tracking?",
        fontsize=18,
        weight="bold",
        color=navy,
    )
    fig.text(
        0.04,
        0.845,
        "Same starting weights, velocity penalty and 202,752 PPO steps"
        " per branch   •   200 paired paths per seed",
        fontsize=11,
        color="#425F77",
    )

    x = np.arange(len(COMBINED))
    for ax, title in ((a, "Mean tracking error"), (b, "Randomized minus control by seed")):
        ax.set_title(title, fontsize=13, loc="left", pad=12, color=navy, weight="bold")
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE8EE")
        ax.set_xticks(x, ["Nominal", "Low", "Medium", "High"])
        ax.tick_params(length=0, pad=7, colors=navy)
        ax.set_ylabel("Millimetres", color=navy, labelpad=6)
        ax.margins(x=0.08, y=0.12)

    for name, key, color, offset in (
        ("Control", "control_mm", rust, -0.035),
        ("Randomized", "dr_mm", teal, 0.035),
    ):
        y = [row[key] for row in summary]
        sd = [row[key + "_sd"] for row in summary]
        a.errorbar(
            x + offset,
            y,
            yerr=sd,
            capsize=4,
            lw=2.3,
            elinewidth=1.1,
            color=color,
            marker="o",
            label=name,
        )
    b.axhline(0, color=navy, lw=1)
    for seed, offset, color in zip(SEEDS, (-0.23, 0, 0.23), (teal, rust, "#4765AA")):
        changes = [r["delta_mm"] for r in by_seed if r["seed"] == seed]
        b.bar(x + offset, changes, width=0.20, color=color, label=f"Seed {seed}")

    for ax in (a, b):
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    fig.text(
        0.5,
        0.081,
        "Whiskers show one sample SD across training seeds."
        " Negative bars indicate lower error with randomization.",
        ha="center",
        color=navy,
    )
    fig.text(
        0.5,
        0.038,
        "Stress increases command delay, backlash and PD gain mismatch together."
        " Only delay and backlash varied in training.",
        ha="center",
        color="#425F77",
    )
    fig.savefig(dest / "comparison.png", dpi=170)
    plt.close(fig)


def report(folder, task):
    headline = {}
    if task in ("all", "b1"):
        headline["b1"] = b1_report(folder)
    if task in ("all", "b2"):
        headline["b2"] = b2_report(folder)
    if task in ("all", "b2", "ablation"):
        headline["ablation"] = ablation_report(folder)
    headline["evaluation"] = json.loads((folder / f"{task}_inputs.json").read_text())["fingerprint"]
    atomic_json(OUT / f"{task}_summary.json", headline)
    print("Saved results in", OUT)


# --- ROBUSTNESS FIGURE ---
def chart(stats, measurements, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    navy, teal, orange, blue = "#142F47", "#007567", "#BB5721", "#3F65A8"
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 6.9), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=0.065, right=0.96, top=0.74, bottom=0.31, wspace=0.24)
    fig.text(
        0.04,
        0.92,
        "SO-101    /    Tracking under servo mismatch",
        fontsize=19,
        color=navy,
        weight="bold",
    )
    fig.text(
        0.04,
        0.854,
        "Mean 3D tip error in millimetres   •   200 paired paths per condition"
        "   •   Seeds 7, 42 and 123",
        fontsize=12,
        color="#425F77",
    )
    for ax, title in (
        (a, "Tracking error as disturbances increase"),
        (b, "Effect of adding gain mismatch"),
    ):
        ax.set_title(title, loc="left", weight="bold", fontsize=13, color=navy, pad=16)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE8EE")
        ax.tick_params(length=0, pad=7, colors=navy)

    x = np.arange(4)
    for kind, series, shift, c, style, lab in (
        ("before", COMBINED, -0.055, orange, "-", "Start"),
        ("final", COMBINED, 0.055, teal, "-", "Final"),
        ("final", LEVELS, 0, blue, "--", "Final, fixed gains"),
    ):
        y = [stats[kind, k]["error_mm"] for k in series]
        sd = [stats[kind, k]["error_mm_sd"] for k in series]
        a.plot(
            x, y, color=c, ls=style, lw=2.4, marker="o" if style == "-" else "s", ms=5, label=lab
        )
        if style == "-":
            a.errorbar(x + shift, y, yerr=sd, fmt="none", capsize=4, color=c, lw=1.3, alpha=0.76)
    a.set_xticks(x, ["Nominal", "Low", "Medium", "High"])
    a.set_ylabel("Error (mm)", color=navy, labelpad=6)
    a.margins(x=0.08, y=0.1)
    a.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        frameon=False,
        fontsize=9.5,
        columnspacing=1.25,
        handlelength=2,
    )

    yvals = {
        (r["seed"], r["setting"]): r["error_mm"] for r in measurements if r["policy"] == "final"
    }
    b.axhline(0, color=navy, lw=1.1)
    for seed, shift, c in zip(SEEDS, (-0.22, 0, 0.22), (teal, orange, blue)):
        delta = [yvals[seed, COMBINED[i]] - yvals[seed, LEVELS[i]] for i in range(1, 4)]
        b.bar(x[1:] + shift, delta, width=0.19, color=c, label=f"Seed {seed}", zorder=3)
    b.set_xticks(x[1:], ["Low", "Medium", "High"])
    b.set_ylabel("Change in error (mm)", color=navy, labelpad=6)
    b.margins(y=0.15)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=9.5)

    fig.text(
        0.5,
        0.119,
        "Low    20 ms / ±0.25° / ±10%"
        "          Medium    40 ms / ±0.50° / ±20%"
        "          High    60 ms / ±0.75° / ±30%",
        ha="center",
        fontsize=11,
        color=navy,
        weight="bold",
    )
    fig.text(
        0.5,
        0.065,
        "Whiskers show one sample SD across seeds. "
        "Bars compare the same final policy, delay and backlash. "
        "Positive values mean worse tracking.",
        ha="center",
        fontsize=10,
        color="#415E76",
    )
    fig.savefig(dest / "robustness.png", dpi=175)
    plt.close(fig)
