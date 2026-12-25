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
        for epoch in range(start // per_epoch, (stop - 1) // per_epoch + 1):
            key, shuffle_seed = np.random.SeedSequence((seed, epoch)).generate_state(2, dtype=np.uint64)
            order = np.random.default_rng(shuffle_seed).permutation(len(dataset))
            first = max(0, start - epoch * per_epoch)
            last = min(per_epoch, stop - epoch * per_epoch)
            for indices in order[first * batch_size:last * batch_size].reshape(-1, batch_size):
                yield indices, key

    # Worker seeds must not consume the model RNG.
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=None, sampler=batches(), generator=generator, **options)
