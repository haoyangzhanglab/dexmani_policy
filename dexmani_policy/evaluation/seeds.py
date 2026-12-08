import random
from collections.abc import Sequence


def validate_seeds(seeds: Sequence[int], name: str) -> None:
    if not seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError(f"{name} must contain integers in [0, 2**32)")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{name} contains duplicate seeds")


def group_episode_seeds(pool: Sequence[int], eval_seeds: Sequence[int], episodes_per_seed: int) -> dict[int, list[int]]:
    validate_seeds(pool, "Episode seed pool")
    remaining = sorted(pool)
    required = len(eval_seeds) * episodes_per_seed
    if len(remaining) < required:
        raise ValueError(f"Episode seed pool has {len(remaining)} seeds, need {required}")
    groups = {}
    for eval_seed in eval_seeds:
        group = random.Random(eval_seed).sample(remaining, episodes_per_seed)
        groups[eval_seed] = group
        selected = set(group)
        remaining = [seed for seed in remaining if seed not in selected]
    return groups
