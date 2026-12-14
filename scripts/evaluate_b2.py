"""B2 path banks, deterministic rollouts, and command and motion measurements."""

import json
from dataclasses import asdict
import numpy as np

from envs.tracking_env import DT, OUTPUT, SCHEDULE, PathSpec, check_cycle
from envs.servo_tracking_env import ServoEffects, ServoTrackingEnv

GRID = tuple(ServoEffects(d, b / 4) for d in range(4) for b in range(4))
TEST = OUTPUT.parent / "domain_randomization" / "fresh_paths.json"
SETTINGS = dict(
    nominal=ServoEffects(),
    low=ServoEffects(1, 0.25),
    medium=ServoEffects(2, 0.5),
    high=ServoEffects(3, 0.75),
)

MOTION = (
    "tip_accel",
    "length_ratio",
    "cmd_rate_change",
    "full_flip_pct",
    "pan_full_flip_pct",
    "q_flip_pct",
)


# --- ONE TRACKING EPISODE ---
def run_episode(sim, policy, idx):
    """Use the same reset, controller timing and scoring for each servo condition."""
    columns = policy.observation_space.shape[0]
    if columns not in (29, 32):
        raise ValueError("Expected a V4 or B2 policy")
    seed = 920000 + idx
    obs, _ = sim.reset(seed=seed, options={"path_index": idx})
    errors = []
    changes = []

    while True:
        action, _ = policy.predict(obs[:columns], deterministic=True)
        obs, _, term, trunc, info = sim.step(action)
        if info["tracking"]:
            if errors:
                changes.append(info["action_change"])
            errors.append(1000 * info["true_distance_m"])
        if term or trunc:
            break

    spec = sim.trajectory
    measured = np.asarray(errors)
    complete = info["termination_reason"] == "complete"
    if complete and len(measured) != sim.duration:
        raise RuntimeError("Incomplete tracking record")
    return dict(
        index=idx,
        reset_seed=seed,
        shape=spec.shape,
        radius_mm=spec.radius * 1000,
        period_s=spec.period,
        initial_reach=int(info["approach_ok"]),
        approach_s=info["approach_steps"] * sim.control_dt,
        completed=int(complete),
        reason=info["termination_reason"],
        collision=int(info["collision"]),
        tracking_steps=len(errors),
        planned_steps=sim.duration,
        error_mm=float(measured.mean()) if errors else None,
        rms_mm=float(np.sqrt(np.mean(measured**2))) if errors else None,
        peak_mm=float(measured.max()) if errors else None,
        within10_pct=100 * np.count_nonzero(measured <= 10) / sim.duration,
        within20_pct=100 * np.count_nonzero(measured <= 20) / sim.duration,
        smoothness=float(np.mean(changes)) if changes else None,
    )


def summarize(rows):
    completed = [row for row in rows if row["completed"]]
    metrics = dict(
        n=len(rows),
        finished=len(completed),
        collisions=sum(r["collision"] for r in rows),
        approach_pct=100 * np.mean([r["initial_reach"] for r in rows]),
    )
    for key in ("error_mm", "rms_mm", "peak_mm", "within10_pct", "within20_pct", "smoothness"):
        sample = rows if key.startswith("within") else completed
        metrics[key] = float(np.mean([r[key] for r in sample])) if sample else None
    return metrics


# --- MOTION AND JITTER MEASUREMENTS ---
class Trace(ServoTrackingEnv):
    def step(self, action):
        outcome = super().step(action)
        if outcome[-1]["tracking"]:
            self.trace.append(outcome[-1]["ee_position"].copy())
            self.commands.append(self.command.copy())
            self.angles.append(self.data.qpos[self.arm_qids].copy())
        return outcome


def episode(job, sim, agent, extra, settings):
    key, i = job
    n = len(sim.paths) - len(extra)
    effect = GRID[extra[i - n]["domain"]] if key == "fresh" else settings[key]
    sim.effects = effect
    sim.trace, sim.commands, sim.angles = [], [], []
    row = run_episode(sim, agent, i)
    row.update(setting=key, delay_steps=effect.delay_steps, backlash_deg=effect.backlash_deg)

    if not row["completed"]:
        return dict(
            row,
            tip_accel=None,
            length_ratio=None,
            cmd_rate_change=None,
            full_flip_pct=None,
            pan_full_flip_pct=None,
            q_flip_pct=None,
        )

    x = np.asarray(sim.trace)
    ref = sim.points[np.arange(1, len(x) + 1) % sim.trajectory.steps]
    rate = np.diff(sim.commands, axis=0) / DT
    observed = np.diff(sim.angles, axis=0) / DT
    flips = (
        (rate[1:] * rate[:-1] < -1e-10)
        & (np.abs(rate[1:]) > 0.39999)
        & (np.abs(rate[:-1]) > 0.39999)
    )

    return dict(
        row,
        tip_accel=np.sqrt(np.mean(np.sum((np.diff(x, n=2, axis=0) / DT**2) ** 2, axis=1))),
        length_ratio=(
            np.linalg.norm(np.diff(x, axis=0), axis=1).sum()
            / np.linalg.norm(np.diff(ref, axis=0), axis=1).sum()
        ),
        cmd_rate_change=np.mean(np.abs(np.diff(rate, axis=0))),
        full_flip_pct=100 * flips.mean(),
        pan_full_flip_pct=100 * flips[:, 0].mean(),
        q_flip_pct=100 * np.mean(observed[1:] * observed[:-1] < -1e-10),
    )


# --- PER-SEED METRICS ---
def summarize_tracking(seed, key, rows):
    completed = [r for r in rows if int(r["completed"])]
    result = dict(
        seed=seed,
        setting=key,
        n=len(rows),
        finished=len(completed),
        collisions=sum(int(r["collision"]) for r in rows),
        missed_approach=sum(1 - int(r["initial_reach"]) for r in rows),
        over50=sum(float(r["error_mm"]) > 50 for r in completed),
    )
    for field in (
        "error_mm",
        "rms_mm",
        "peak_mm",
        "within10_pct",
        "within20_pct",
        "smoothness",
        *MOTION,
    ):
        sample = rows if field.startswith("within") else completed
        vals = [float(r[field]) for r in sample if r[field] not in (None, "")]
        result[field] = float(np.mean(vals)) if vals else None
    errors = [float(r["error_mm"]) for r in completed]
    result["median_error_mm"] = float(np.median(errors)) if errors else None
    result["p95_error_mm"] = float(np.percentile(errors, 95)) if errors else None
    return result


def fresh_paths():
    """One unseen trajectory per shape, schedule and delay/backlash pair."""
    rng = np.random.default_rng(3213)
    cases = []
    with ServoTrackingEnv("comparison") as env:
        env.reset(seed=0)
        for radius, period in SCHEDULE:
            for shape in ("circle", "eight"):
                for j in rng.permutation(len(GRID)):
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
                            cases.append(
                                dict(path=asdict(spec), domain=int(j), peak_rad_s=float(rate))
                            )
                            break
                    else:
                        raise RuntimeError("No feasible reference")
    TEST.parent.mkdir(parents=True, exist_ok=True)
    TEST.write_text(json.dumps(cases, indent=2))
