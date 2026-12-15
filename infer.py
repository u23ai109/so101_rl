"""Run a saved SO-101 policy and show its live MuJoCo animation.

Circle (path 68):
    python infer.py b2

Larger figure eight (path 133, 100 x 50 mm):
    python infer.py b2 --index 133

Reaching:
    python infer.py b1

Add --headless to print statistics without opening the animation.
"""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import shutil
from statistics import mean
import sys
from time import perf_counter, sleep

import torch
from stable_baselines3 import PPO

from envs.servo_tracking_env import ServoTrackingEnv
from scripts.evaluate_b1 import RESET_BASE, ROOT, environment
from scripts.evaluate_robustness import COMBINED, CONDITIONS

DEFAULT_INDEX = {"b1": 26, "b2": 68}
STRESS_SETTING = dict(zip(("nominal", "low", "medium", "high"), COMBINED, strict=True))


def viewer_context(sim, show_window):
    if show_window:
        from mujoco import viewer

        return viewer.launch_passive(sim.model, sim.data)
    return nullcontext()


def rollout(sim, policy, observation, show_window):
    """Return terminal info and the tip error at each moving-target step."""
    tracking_errors = []
    with viewer_context(sim, show_window) as window:
        if window is not None:
            window.cam.lookat[:] = (0.12, 0.0, 0.18)
            window.cam.distance = 0.95
            window.cam.azimuth = 180 if hasattr(sim, "trajectory") else 110
            window.cam.elevation = 0 if hasattr(sim, "trajectory") else -22
            window.sync()
        while window is None or window.is_running():
            tick_start = perf_counter()
            action, _ = policy.predict(observation, deterministic=True)
            with window.lock() if window is not None else nullcontext():
                observation, _, terminated, truncated, info = sim.step(action)
            if info.get("tracking"):
                tracking_errors.append(1000 * info["true_distance_m"])
            if window is not None:
                window.sync()
                sleep(max(0, sim.control_dt - (perf_counter() - tick_start)))
            if terminated or truncated:
                if window is not None:
                    sleep(1.0)
                return info, tracking_errors
    return None, tracking_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("b1", "b2"))
    parser.add_argument("--checkpoint", type=Path, help="defaults to best_b1.zip or best_b2.zip")
    parser.add_argument("--index", type=int, help="zero-based goal for B1 or path for B2")
    parser.add_argument("--stress", choices=tuple(STRESS_SETTING), help="B2 servo test condition")
    display = parser.add_mutually_exclusive_group()
    display.add_argument(
        "--headless", action="store_true", help="run without the animation and print statistics"
    )
    display.add_argument("--view", action="store_true", help="show the animation (the default)")
    args = parser.parse_args()

    if args.task == "b1" and args.stress is not None:
        parser.error("--stress is available for B2")
    checkpoint = args.checkpoint or ROOT / f"best_{args.task}.zip"
    if not checkpoint.is_file():
        parser.error(f"checkpoint file does not exist: {checkpoint}")
    # macOS requires MuJoCo's launcher to keep the native GUI on the main thread.
    if not args.headless and sys.platform == "darwin" and "MJPYTHON_BIN" not in os.environ:
        launcher = Path(sys.executable).parent / "mjpython"
        if not launcher.is_file():
            found = shutil.which("mjpython")
            if found is None:
                parser.error("Activate the environment containing MuJoCo and mjpython.")
            launcher = Path(found)
        os.execv(str(launcher), [str(launcher), *sys.argv])
    index = DEFAULT_INDEX[args.task] if args.index is None else args.index

    if args.task == "b1":
        sim = environment("adaptive_11mm")
        count = len(sim.goals)
        reset_seed = RESET_BASE + index
        options = {"goal_index": index}
        episode_label = f"target {index}, adaptive speed"
    else:
        stress = args.stress or "nominal"
        sim = ServoTrackingEnv("comparison", effects=CONDITIONS[STRESS_SETTING[stress]])
        sim.velocity_penalty = True
        count = len(sim.paths)
        reset_seed = 920000 + index
        options = {"path_index": index}
        episode_label = f"path {index}, {stress} servo stress"

    with sim:
        if not 0 <= index < count:
            parser.error(f"--index must be between 0 and {count - 1} for {args.task.upper()}")
        torch.set_num_threads(1)
        policy = PPO.load(checkpoint, device="cpu")
        if (
            policy.observation_space.shape != sim.observation_space.shape
            or policy.action_space.shape != sim.action_space.shape
        ):
            parser.error(f"{checkpoint.name} does not match the {args.task.upper()} environment")

        print(
            f"{args.task.upper()} | {checkpoint.name} | seed {policy.seed} | {episode_label}",
            flush=True,
        )
        observation, _ = sim.reset(seed=reset_seed, options=options)
        info, tracking_errors = rollout(sim, policy, observation, not args.headless)

    if info is None:
        print("Viewer closed before the episode finished.")
        return
    reason = info["termination_reason"]
    if reason == "numerical_failure":
        raise RuntimeError("Nonfinite MuJoCo state during inference")
    print(f"Outcome: {reason} | Collision: {'yes' if info['collision'] else 'no'}")

    if args.task == "b1":
        print(
            f"Final error: {1000 * info['true_distance_m']:.2f} mm | "
            f"Longest hold within 10 mm: {info['max_strict_hold_seconds']:.3f} s"
        )
    else:
        print(f"Reached the start within 20 mm: {'yes' if info['approach_ok'] else 'no'}")
        if tracking_errors:
            print(
                f"Mean tracking error: {mean(tracking_errors):.2f} mm | "
                f"Peak: {max(tracking_errors):.2f} mm | "
                f"Tracking steps: {len(tracking_errors)}/{sim.duration}"
            )


if __name__ == "__main__":
    main()
