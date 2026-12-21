"""Seeded batches of whole windows, resumable at any optimizer step."""

import numpy as np
import torch
from torch.utils.data import DataLoader

from dexmani_policy.common.validation import positive_int


def full_batches(size, batch_size):
    count = size // positive_int(batch_size, "batch_size")
    if not count:
        raise ValueError(f"Only {size} samples for batch_size={batch_size}. Reduce dataloader.batch_size.")
    return count


def window_loader(dataset, *, seed, start, stop, per_epoch, batch_size, **options):
    """Resume the original permutation directly, without reading skipped windows."""
    def batches():
        for step in range(start, stop):
            epoch, batch = divmod(step, per_epoch)
            if step == start or batch == 0:
                key, shuffle_seed = np.random.SeedSequence((seed, epoch)).generate_state(2, dtype=np.uint64)
                order = np.random.default_rng(shuffle_seed).permutation(len(dataset))
            offset = batch * batch_size
            yield order[offset:offset + batch_size], key

    # Worker seeds must not consume the model RNG.
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=None, sampler=batches(), generator=generator, **options)
