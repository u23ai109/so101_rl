"""Deterministic, paired SO-101 episode generation for the submission evaluation."""

import hashlib
import json
import multiprocessing as mp
import time

import numpy as np
import torch
from stable_baselines3 import PPO

from envs.servo_tracking_env import ServoEffects
from envs.tracking_env import BANK, PathSpec
from scripts import evaluate_b1 as b1, evaluate_b2 as tracking
from scripts.evaluate_b2 import TEST, SETTINGS
from scripts.checkpoints import SEEDS, initial, nominal, final, control

BASE = b1.ROOT
OUT = BASE / "results/evaluation"
LEVELS = ("nominal", "low", "medium", "high")
COMBINED = ("nominal", "combined_1", "combined_2", "combined_3")
CONDITIONS = dict(SETTINGS)
for level in range(1, 4):
    CONDITIONS[COMBINED[level]] = ServoEffects(level, 0.25 * level, level / 10)


# --- CHECKPOINTS AND TEST GROUPS ---
def checkpoint(kind, seed):
    if kind == "reach":
        return initial(seed)
    if kind == "before":
        return nominal(seed) / "best_development.zip"
    if kind == "control":
        return control(seed) / "matched_budget.zip"
    if kind == "final":
        return final(seed) / "matched_budget.zip"
    raise ValueError(f"Unknown policy {kind}")


def groups(task):
    if task in ("all", "b2", "ablation"):
        kinds = ("control", "final") if task == "ablation" else ("before", "control", "final")
        for seed in SEEDS:
            for setting in COMBINED:
                for kind in kinds:
                    yield kind, seed, setting, 200
    if task in ("all", "b2"):
        for seed in SEEDS:
            for setting in LEVELS[1:]:
                yield "final", seed, setting, 200
            yield "final", seed, "fresh", 128
    if task in ("all", "b1"):
        for seed in SEEDS:
            for mode in b1.MODES:
                yield "reach", seed, mode, b1.COUNT


# --- HELD-OUT TARGETS AND INPUT HASHES ---
def check_inputs(task):
    files = [
        BASE / "scripts/evaluate_robustness.py",
        BASE / "scripts/evaluate_b1.py",
        *sorted((BASE / "envs").glob("*.py")),
        *sorted((BASE / "assets/so101").glob("*.xml")),
        BASE / "assets/so101/kinematics.json",
        BASE / "results/workspace/workspace_train.npz",
    ]
    files.extend(sorted((BASE / "assets/so101/assets").glob("*.stl")))

    if task in ("all", "b1"):
        files.append(b1.TARGETS)
        with (
            np.load(b1.TARGETS) as test,
            np.load(b1.TARGETS.with_name("workspace_train.npz")) as train,
        ):
            held = set(map(tuple, test["tcp"].round(8)))
            if (
                len(held) != len(test["tcp"])
                or len(held) != 500
                or held.intersection(map(tuple, train["tcp"].round(8)))
            ):
                raise ValueError("B1 held-out target check failed")

    if task in ("all", "b2", "ablation"):
        files += [BANK, TEST]
        files += [BASE / "scripts/evaluate_b2.py", BASE / "scripts/checkpoints.py"]
        bank = json.loads(BANK.read_text())
        mixed = json.loads(TEST.read_text())
        paths = [json.dumps(r["path"], sort_keys=True) for r in bank["comparison"] + mixed]
        seen = {json.dumps(r["path"], sort_keys=True) for r in bank["train"] + bank["dev"]}
        if (
            len(bank["comparison"]) != 200
            or len(mixed) != 128
            or len(set(paths)) != 328
            or seen.intersection(paths)
        ):
            raise ValueError("B2 held-out trajectory check failed")

    for kind, seed in sorted({(k, s) for k, s, _, _ in groups(task)}):
        files.append(checkpoint(kind, seed))
    return {str(p.relative_to(BASE)): b1.digest(p) for p in files}


# --- WORKER SETUP ---
def initialize():
    global loaded, sim
    torch.set_num_threads(1)
    loaded = None
    sim = None
    b1.sims = {}


def load(kind, seed):
    global loaded, sim, agent, extra
    if loaded == (kind, seed):
        return
    if sim is not None:
        sim.close()
        sim = None
    for reach_env in b1.sims.values():
        reach_env.close()
    b1.sims = {}
    path = checkpoint(kind, seed)
    if kind == "reach":
        b1.initialize(path)
        policy = b1.policy
    else:
        policy = agent = PPO.load(path, device="cpu")
        sim = tracking.Trace("comparison")
        sim.velocity_penalty = kind in ("final", "control")
        extra = json.loads(TEST.read_text())
        sim.paths.extend(PathSpec(**row["path"]) for row in extra)
    expected = 29 if kind == "reach" else 32
    if (
        policy.seed != seed
        or policy.observation_space.shape != (expected,)
        or policy.action_space.shape != (5,)
    ):
        raise ValueError(f"Unexpected checkpoint {path}")
    loaded = (kind, seed)


# --- EPISODE REPLAY ---
def episode(job):
    kind, seed, setting, index = job
    load(kind, seed)
    if kind == "reach":
        return b1.episode((setting, index))
    row = tracking.episode((setting, index), sim, agent, extra, CONDITIONS)

    env = sim
    factors = env.gain_factors
    frac = env.effects.gain_fraction
    rng = np.random.default_rng([920000 + index, 3417])
    expected = 1 + frac * rng.uniform(-1.0, 1.0, size=factors.shape)
    ids = env.arm_ids
    kp, kd = expected[0] * env.nominal_kp, expected[1] * env.nominal_kd
    if not (
        np.array_equal(factors, expected)
        and np.array_equal(env.model.actuator_gainprm[ids, 0], kp)
        and np.array_equal(env.model.actuator_biasprm[ids, 1], -kp)
        and np.array_equal(env.model.actuator_biasprm[ids, 2], -kd)
    ):
        raise ValueError("Actuator gain replay mismatch")

    return dict(
        seed=seed,
        policy=kind,
        **row,
        gain_fraction=frac,
        kp_factors=json.dumps(factors[0].tolist()),
        kd_factors=json.dumps(factors[1].tolist()),
    )


def label(kind, seed, setting):
    return f"{kind}_{seed}_{setting}"


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


# --- EVALUATION AND CACHE ---
def run(task, workers, fresh=False, smoke=False):
    from importlib.metadata import version
    import platform

    folder = OUT / ("smoke" if smoke else "episodes")
    folder.mkdir(parents=True, exist_ok=True)

    hashes = check_inputs(task)
    context = dict(
        inputs=hashes,
        python=platform.python_version(),
        platform=platform.platform(),
        packages={
            p: version(p) for p in ["torch", "numpy", "stable-baselines3", "mujoco", "gymnasium"]
        },
    )
    fingerprint = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
    manifest = folder / f"{task}_inputs.json"
    atomic_json(manifest, dict(**context, fingerprint=fingerprint))

    batches = list(groups(task))
    total = sum(n for *_, n in batches) if not smoke else len(batches)
    print(f"Checking {total:,} episodes with {workers} workers", flush=True)
    start = time.monotonic()
    done = 0

    with mp.get_context("spawn").Pool(workers, initializer=initialize) as pool:
        for kind, seed, setting, n in batches:
            name = label(kind, seed, setting)
            csvfile = folder / (name + ".csv")
            meta = csvfile.with_suffix(".json")
            n = 1 if smoke else n
            done += n

            if not fresh and meta.exists() and csvfile.exists():
                old = json.loads(meta.read_text())
                if old == dict(
                    fingerprint=fingerprint, sha256=b1.digest(csvfile), count=n, name=name
                ):
                    print(f"{done}/{total}  verified cache  {name}", flush=True)
                    continue

            first = 200 if setting == "fresh" else 0
            tasks = [(kind, seed, setting, i) for i in range(first, first + n)]
            rows = list(pool.imap(episode, tasks, chunksize=2 if not smoke else 1))
            if [r["index"] for r in rows] != list(range(first, first + n)):
                raise RuntimeError("Incomplete episode coverage")

            b1.write_csv(csvfile, rows)
            atomic_json(
                meta, dict(fingerprint=fingerprint, sha256=b1.digest(csvfile), count=n, name=name)
            )

            if kind == "reach":
                msg = f"{sum(r['success'] for r in rows)} successes"
            else:
                errors = [r["error_mm"] for r in rows if r["completed"]]
                msg = (
                    f"{len(errors)} finished, {np.mean(errors):.4f} mm"
                    if errors
                    else "none finished"
                )
            print(f"{done}/{total}  {name}  {msg}  {time.monotonic() - start:.0f}s", flush=True)

    if hashes != check_inputs(task):
        raise RuntimeError("Inputs changed during evaluation. Rerun to refresh the affected cache.")
    return folder
