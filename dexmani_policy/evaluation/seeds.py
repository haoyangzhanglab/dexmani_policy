import random
from collections.abc import Sequence

EVAL_POOL_SHUFFLE_SEED = 0
EVAL_GROUP_SIZE = 50


def validate_seeds(seeds: Sequence[int], name: str) -> None:
    if not seeds:
        raise ValueError(f"{name} is empty")
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError(f"{name} must contain integers in [0, 2**32)")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{name} contains duplicate seeds")


def group_episode_seeds(pool: Sequence[int], eval_seeds: Sequence[int], episodes_per_seed: int) -> dict[int, list[int]]:
    validate_seeds(pool, "Episode seed pool")
    if not 1 <= episodes_per_seed <= EVAL_GROUP_SIZE:
        raise ValueError(f"DexManiSim episodes_per_seed must be in [1, {EVAL_GROUP_SIZE}]")
    shuffled_pool = sorted(pool)
    random.Random(EVAL_POOL_SHUFFLE_SEED).shuffle(shuffled_pool)
    groups = {}
    group_count = len(shuffled_pool) // EVAL_GROUP_SIZE
    for group_id in eval_seeds:
        if not 0 <= group_id < group_count:
            raise ValueError(
                f"Invalid group ID {group_id}: pool of {len(pool)} seeds supports {group_count} "
                f"complete groups of {EVAL_GROUP_SIZE} (IDs start at 0)"
            )
        start = group_id * EVAL_GROUP_SIZE
        groups[group_id] = shuffled_pool[start:start + episodes_per_seed]
    return groups
