"""Paths shared by training, evaluation and plotting."""

from envs.tracking_env import OUTPUT
from scripts.evaluate_b1 import source, SEEDS as SEEDS

ROOT = OUTPUT.parent / "multiseed"


def initial(seed):
    return source(seed) / "best_development.zip"


def nominal(seed):
    return ROOT / f"seed_{seed}" / "nominal"


def final(seed):
    return ROOT / f"seed_{seed}" / "velocity_penalty"


def control(seed):
    return ROOT / f"seed_{seed}" / "no_dr"
