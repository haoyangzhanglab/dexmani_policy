import numpy as np

from dexmani_policy.common.config import FIXED_OBSERVATION_SHAPES
from dexmani_policy.datasets.episode_store import EpisodeStore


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
    ):
        self.episode_store = episode_store
        self.obs_horizon = obs_horizon
        self.action_key = action_key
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
        valid = (local >= 0) & (local < lengths)
        local = np.clip(local, 0, lengths - 1)
        rows = self.starts[episode] + local
        packed = self.vector_starts[episode] + local

        batch = {}
        if keys is None:
            keys = self.episode_store.data
        for key in keys:
            length = None if key == self.action_key else self.obs_horizon
            if key in self.vectors:
                batch[key] = self.vectors[key][packed[:, :length]]
            else:
                batch[key] = self.episode_store.read_rows_by_chunk(key, rows[:, :length])
        return batch, valid, rows
