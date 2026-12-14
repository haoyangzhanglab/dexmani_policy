from math import ceil

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from dexmani_policy.common.config import FIXED_OBSERVATION_SHAPES, positive_int
from dexmani_policy.common.pytorch_util import dict_apply
from dexmani_policy.datasets.episode_store import EpisodeStore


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


class SequenceSampler:
    def __init__(
        self,
        episode_store: EpisodeStore,
        horizon: int,
        *,
        episode_mask: np.ndarray,
        obs_horizon: int,
        action_key: str | None = None,
        n_action_steps: int = 1,
        mask_action_padding: bool = False,
    ):
        self.episode_store = episode_store
        self.obs_horizon = obs_horizon
        self.action_key = action_key
        self.mask_action_padding = mask_action_padding
        # Use episode-local frame numbers for both Zarr and the packed low-dimensional data.
        self.starts = episode_store.episode_starts[episode_mask]
        self.lengths = episode_store.episode_lengths[episode_mask]
        self.vector_starts = self.lengths.cumsum() - self.lengths
        pad_before, pad_after = obs_horizon - 1, n_action_steps - 1
        counts = np.maximum(self.lengths - horizon + pad_before + pad_after + 1, 0)
        self.window_offsets = np.r_[0, counts.cumsum()]
        self.frame_offsets = np.arange(horizon) - pad_before

        rows = np.flatnonzero(episode_mask.repeat(episode_store.episode_lengths))
        self.vectors = {
            key: episode_store.read_vectors(key, rows)
            for key in episode_store.data if key in FIXED_OBSERVATION_SHAPES or key in (action_key, "proprio")
        }

    def __len__(self):
        return int(self.window_offsets[-1])

    def sample_batch(self, indices, keys=None):
        """Read full actions and the observation prefix, padding inside each episode."""
        indices = np.asarray(indices, dtype=np.int64)[:, None]
        if (indices < 0).any():
            raise IndexError("Negative window indices would silently pad the first episode")
        episode = np.searchsorted(self.window_offsets[1:], indices, side="right")
        lengths = self.lengths[episode]
        local = indices - self.window_offsets[episode] + self.frame_offsets
        valid = (local >= 0) & (local < lengths) if self.mask_action_padding else None
        np.clip(local, 0, lengths - 1, out=local)
        # Only actions use the full horizon. Zarr fields use the observation prefix.
        rows = self.starts[episode] + local[:, :self.obs_horizon]
        packed = self.vector_starts[episode] + local

        batch = {}
        if keys is None:
            keys = self.episode_store.data
        for key in keys:
            if key in self.vectors:
                length = None if key == self.action_key else self.obs_horizon
                batch[key] = self.vectors[key][packed[:, :length]]
            else:
                batch[key] = self.episode_store.read_rows_by_chunk(key, rows)
        return batch, valid, rows


class WindowDataset(Dataset):
    """Fetch whole batches during training and support ordinary dataset[i] inspection."""

    sampler: SequenceSampler

    def __len__(self):
        return len(self.sampler)

    def __getitem__(self, indices):
        if np.isscalar(indices):
            return dict_apply(self.get_batch([indices]), lambda x: x[0])
        return self.get_batch(indices)
