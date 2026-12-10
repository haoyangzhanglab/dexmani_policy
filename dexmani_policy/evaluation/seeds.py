import random
from collections.abc import Sequence

DEFAULT_EVAL_SEEDS = (0, 1, 2)
DEFAULT_EPISODES_PER_SEED = 50


def validate_seeds(seeds: Sequence[int], name: str) -> None:
    if not seeds:
        raise ValueError(f"{name} is empty")
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError(f"{name} must contain integers in [0, 2**32)")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{name} contains duplicate seeds")


def sample_episode_seeds(pool: Sequence[int], eval_seed: int, episodes_per_seed: int) -> list[int]:
    validate_seeds(pool, "Episode seed pool")
    if not 1 <= episodes_per_seed <= len(pool):
        raise ValueError(f"DexManiSim episodes_per_seed must be in [1, {len(pool)}], got {episodes_per_seed}")
    seeds = sorted(pool)
    random.Random(eval_seed).shuffle(seeds)
    return seeds[:episodes_per_seed]
