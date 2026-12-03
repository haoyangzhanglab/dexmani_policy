import random

from dexmani_policy.common.config import positive_int
from dexmani_policy.env_runner.dexjoco_runner import DexJoCoRunner


def validate_evaluation_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Evaluation seed must be an integer in [0, 2**32)")


def validate_seed_pool(pool):
    if not pool:
        raise ValueError("Evaluation seeds must be nonempty")
    for seed in pool:
        validate_evaluation_seed(seed)
    if len(set(pool)) != len(pool):
        raise ValueError("Duplicate seeds in source pool")
    return pool


def episode_seeds(runner_class, task_name, seed, episodes, *, seeds=None, selection_episodes=None):
    dexjoco = issubclass(runner_class, DexJoCoRunner)
    if seed is None:
        seed = 1000 if dexjoco else 1024
    validate_evaluation_seed(seed)
    selection_episodes = 0 if selection_episodes is None else positive_int(selection_episodes, "selection_episodes")
    if seeds is not None:
        if episodes is not None or selection_episodes:
            raise ValueError("Explicit seeds cannot be combined with an episode count")
        return seed, validate_seed_pool(list(seeds)), []
    if episodes is None:
        episodes = 50 if dexjoco else 100
    positive_int(episodes, "episodes")
    if dexjoco:
        # LeRobot evaluates consecutive reset seeds beginning at its configured seed.
        stop = seed + episodes
        validate_evaluation_seed(stop + selection_episodes - 1)
        return seed, list(range(seed, stop)), list(range(stop, stop + selection_episodes))
    pool = sorted(validate_seed_pool(runner_class.load_seed_pool(task_name)))
    if len(pool) < episodes + selection_episodes:
        raise ValueError(
            f"Seed pool has {len(pool)} seeds; need {episodes} test + "
            f"{selection_episodes} selection seeds"
        )
    random.Random(seed).shuffle(pool)
    return seed, pool[:episodes], pool[len(pool) - selection_episodes:]
