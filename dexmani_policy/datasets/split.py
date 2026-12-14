import logging

import numpy as np

from dexmani_policy.common.config import positive_int


def format_split_summary(store, train_mask, val_mask):
    parts = [f"source groups={len(store.source_groups()):,}, segments={store.n_episodes:,}"]
    for name, mask in (("train", train_mask), ("val", val_mask), ("unused", ~(train_mask | val_mask))):
        parts.append(f"{name} groups={len(store.source_groups(mask)):,}/segments={int(mask.sum()):,}")
    return "; ".join(parts)


def split_episodes(
    episode_ids,
    *,
    seed: int = 42,
    max_train_episodes: int | None = None,
    val_episodes: int = 0,
    val_after_train: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    # Keep repeated seeds and segments from one recording in the same split.
    sources = list(dict.fromkeys(episode_ids))
    if type(val_episodes) is not int or not 0 <= val_episodes < len(sources):
        raise ValueError("val_episodes must be a nonnegative integer leaving at least one training source")
    available = len(sources) - val_episodes
    train_count = available
    if max_train_episodes is not None:
        train_count = min(available, positive_int(max_train_episodes, "max_train_episodes"))

    order = np.random.default_rng(seed).permutation(len(sources))
    rank = {sources[i]: position for position, i in enumerate(order)}
    positions = np.array([rank[source] for source in episode_ids])
    # VQ table selection follows the fitting subset. Policy validation stays at the end.
    val_start = train_count if val_after_train else available
    return positions < train_count, (val_start <= positions) & (positions < val_start + val_episodes)


def split_sources(store, train_mask, val_mask):
    return {
        "train_episode_ids": sorted(store.source_groups(train_mask)),
        "val_episode_ids": sorted(store.source_groups(val_mask)),
    }


def check_pretraining_sources(dataset, name, task_name, sources):
    """Count both fitting and model selection against the policy's training budget."""
    store = dataset.episode_store
    logger = logging.getLogger(__name__)
    if task_name != store.attrs["task_name"]:
        logger.warning("Using %s from %s for policy task %s", name, task_name, store.attrs["task_name"])
        return
    held_out = sources & store.source_groups(dataset.val_mask)
    if held_out:
        raise ValueError(f"{name} used {len(held_out)} held-out policy sources")
    extra = sources - store.source_groups(dataset.train_mask)
    if extra:
        logger.warning("%s used %d sources outside the policy training split", name, len(extra))
