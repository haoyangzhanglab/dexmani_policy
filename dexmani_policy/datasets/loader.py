"""Seeded batches of whole windows, resumable at any optimizer step."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch.utils.data import DataLoader

if TYPE_CHECKING:
    from dexmani_policy.datasets.sequence import Batch, BatchIndex, SequenceDataset


def steps_per_epoch(size: int, batch_size: int) -> int:
    """Count full batches only, keeping one optimizer update per batch."""
    count = size // batch_size
    if count < 1:
        raise ValueError(f"Only {size} samples for batch_size={batch_size}. Reduce dataloader.batch_size.")
    return count


def build_dataloader(
    dataset: SequenceDataset[Batch],
    *,
    seed: int,
    start: int,
    stop: int,
    per_epoch: int,
    batch_size: int,
    **options: Any,
) -> DataLoader[Batch]:
    """Resume the original permutation directly, without reading skipped windows."""

    def batches() -> Iterator[BatchIndex]:
        for epoch in range(start // per_epoch, (stop - 1) // per_epoch + 1):
            epoch_key, shuffle_seed = np.random.SeedSequence((seed, epoch)).generate_state(2, dtype=np.uint64)
            order = np.random.default_rng(shuffle_seed).permutation(len(dataset))

            # A resumed run must skip the same windows even when it starts mid-epoch.
            first_batch = max(0, start - epoch * per_epoch)
            stop_batch = min(per_epoch, stop - epoch * per_epoch)
            windows = order[first_batch * batch_size : stop_batch * batch_size]
            for indices in windows.reshape(-1, batch_size):
                yield indices, epoch_key

    # Each index already represents a full batch. Keep worker seeds independent of the model RNG.
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=None, sampler=batches(), generator=generator, **options)
