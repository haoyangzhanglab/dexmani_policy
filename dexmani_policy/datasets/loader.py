"""Epoch order and batch loading for demonstration windows."""

from math import ceil

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from dexmani_policy.common.validation import positive_int


class EpochBatchSampler(Sampler):
    """Slice the seeded window order into batches, including when resuming mid-epoch."""

    def __init__(self, dataset, *, seed, batch_size, shuffle, drop_last=False):
        self.size = len(dataset)
        self.batch_size = positive_int(batch_size, "batch_size")
        self.num_batches = self.size // batch_size if drop_last else ceil(self.size / batch_size)
        self.shuffle = shuffle
        self.augment = dataset.has_random_augmentation
        self.seed = seed
        self.set_epoch(0)

    def set_epoch(self, epoch, start_batch=0):
        self.epoch, self.start_batch = epoch, start_batch

    def __len__(self):
        return self.num_batches - self.start_batch

    def __iter__(self):
        if self.shuffle:
            rng = torch.Generator().manual_seed(self.seed + self.epoch)
            order = torch.randperm(self.size, generator=rng).numpy()
        else:
            order = np.arange(self.size)
        if self.augment:
            # One seed per (epoch, window), independent of worker and batch assignment.
            key = np.random.SeedSequence((self.seed, self.epoch)).generate_state(1, dtype=np.uint64)[0]
        for batch in range(self.start_batch, self.num_batches):
            start = batch * self.batch_size
            indices = order[start:start + self.batch_size]
            if self.augment:
                yield indices, (indices.astype(np.uint64) ^ key).tolist()
            else:
                yield indices


class WindowLoader(DataLoader):
    """Load whole batches and group them within an epoch, including on resume."""

    def __init__(self, dataset, *, seed, batch_size, shuffle, drop_last=False, accumulation=1, **options):
        if options.get("num_workers", 0) == 0:
            options["persistent_workers"] = False
            options.pop("prefetch_factor", None)
        batches = EpochBatchSampler(dataset, seed=seed, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
        if not len(batches):
            raise ValueError("Empty split after batching. Check batch_size and drop_last.")
        generator = torch.Generator().manual_seed(seed)
        super().__init__(dataset, batch_size=None, sampler=batches, generator=generator, **options)
        self.accumulation = positive_int(accumulation, "gradient_accumulation_steps")
        self.updates_per_epoch = ceil(len(batches) / self.accumulation)

    def iter_updates(self, start, stop):
        """Seek to the first unread batch and stream the remaining groups without buffering them."""
        for index in range(start, stop):
            epoch, update = divmod(index, self.updates_per_epoch)
            offset = update * self.accumulation
            if index == start or update == 0:
                self.sampler.set_epoch(epoch, offset)
                batches = iter(self)
            yield index + 1, epoch, batches, min(self.accumulation, self.sampler.num_batches - offset)
