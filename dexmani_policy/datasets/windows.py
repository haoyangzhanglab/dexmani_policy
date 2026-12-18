"""Fixed-length windows with episode-local padding and aligned observation prefixes."""

from copy import copy
from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import Dataset

from dexmani_policy.common.actions import action_window
from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.observations import dexjoco_observation_processing
from dexmani_policy.common.rotation import rebase_eef_rotvec
from dexmani_policy.common.runtime import map_dict
from dexmani_policy.common.validation import positive_float
from dexmani_policy.datasets.episodes import EpisodeStore


class WindowFrames(NamedTuple):
    episode: np.ndarray
    local: np.ndarray
    packed: np.ndarray
    valid: np.ndarray


class EpisodeWindowDataset(Dataset):
    """Split by source and align each window at the last observation, time t.

    Observations and actions both start at t - n_obs_steps + 1. Only actions
    extend to the full horizon. Pad with the first or last frame of this episode.
    """

    sensor_modalities: list[str] | tuple[str, ...]
    has_random_augmentation = False

    def __init__(
        self, store: EpisodeStore, *, horizon: int, n_obs_steps: int, stream_fields,
        seed: int, val_episodes: int, max_train_episodes: int | None,
        action_key: str | None = None, n_action_steps: int = 1, mask_action_padding: bool = False,
    ):
        self.episode_store = store
        self.n_obs_steps = n_obs_steps
        self.action_key = action_key
        self.return_action_mask = mask_action_padding
        self.fields = {key: key for key in self.sensor_modalities}
        if action_key is not None:
            self.fields["action"] = action_key
        self.shape_meta = {key: list(store.frame_shapes[source]) for key, source in self.fields.items()}
        current, future_steps = action_window(horizon, n_obs_steps, n_action_steps)
        # With a per-step loss mask, the current action alone is a valid target.
        self.min_frames = 1 if mask_action_padding else future_steps - (n_action_steps - 1)
        self.frame_offsets = np.arange(horizon) - current
        self.cache_keys = [key for key in store.data if key not in stream_fields]
        train_mask, self.val_mask, self.sources = store.split(
            seed=seed, val_episodes=val_episodes, max_train_episodes=max_train_episodes,
        )
        self.select_episodes(train_mask)

    def select_episodes(self, mask):
        # Local frame numbers address both Zarr and the packed split.
        store = self.episode_store
        self.episode_mask = mask
        self.starts = store.episode_starts[mask]
        self.lengths = store.episode_lengths[mask]
        self.packed_starts = self.lengths.cumsum() - self.lengths
        counts = np.maximum(self.lengths - self.min_frames + 1, 0)
        if not counts.any():
            raise ValueError(f"No usable windows. At least one selected episode must have {self.min_frames} frames")
        self.window_offsets = np.r_[0, counts.cumsum()]
        self.cache = {}

    def cache_episodes(self):
        """Pack only the split that will be iterated, before loader workers fork."""
        for key in self.cache_keys:
            if key not in self.cache:
                self.cache[key] = self.episode_store.read_episodes(key, self.episode_mask)

    def get_validation_dataset(self):
        """Share the store, but index and cache only the explicitly held-out demonstrations."""
        if not self.val_mask.any():
            return None
        validation = copy(self)
        validation.has_random_augmentation = False
        # Mark real targets for every policy without changing which windows are sampled.
        validation.return_action_mask = self.action_key is not None
        validation.select_episodes(self.val_mask)
        return validation

    def __len__(self):
        return int(self.window_offsets[-1])

    def __getitem__(self, index):
        """The sampler supplies a batch. A scalar fetches one example for inspection."""
        indices, epoch_key = index if isinstance(index, tuple) else (index, None)
        single = np.isscalar(indices)
        indices = np.asarray([indices] if single else indices, dtype=np.int64)
        batch, frames = self.read_windows(indices)
        seeds = None
        if self.has_random_augmentation:
            # Augmentation follows the window, independent of batch size and worker assignment.
            seeds = [None] * len(indices) if epoch_key is None else (indices.astype(np.uint64) ^ epoch_key).tolist()
        result = self.window_batch(batch, frames, seeds)
        return map_dict(result, lambda x: x[0]) if single else result

    def window_batch(self, batch, frames: WindowFrames, seeds):
        raise NotImplementedError

    def training_metadata(self, *, validation=False):
        """Bind both splits to the actual source demonstrations and frame boundaries."""
        store = self.episode_store
        attrs = store.attrs
        metadata: dict = {
            "training_windows": {"episodes": store.episode_ranges(self.episode_mask), "num_windows": len(self)},
            "shape_meta": self.shape_meta,
        }
        if self.val_mask.any():
            metadata["validation_episodes"] = store.episode_ranges(self.val_mask)
        if self.action_key is not None:
            metadata["control_dt_s"] = positive_float(attrs["dt"], "dataset dt")

        if self.action_key == "action_rotvec":
            metadata["data_processing"] = dexjoco_observation_processing(
                attrs["data_processing"], self.sensor_modalities,
            )
            metadata["train_group"] = "rand_full" if attrs["randomize"] else "rand_obj"
        else:
            processing = attrs.get("data_processing") or {}
            metadata["data_processing"] = {k: processing[k] for k in self.fields.values() if k in processing} or None
        return metadata

    def fit_normalizer(self, normalizer: LinearNormalizer, *, inherited=None, center_rotvec=False):
        """Keep pretrained coordinates and fit all remaining fields on training frames."""
        if (self.episode_mask & self.val_mask).any():
            raise ValueError("Cannot fit normalization statistics on held-out demonstrations")
        inherited = inherited or {}
        for key, field in normalizer.items():
            if key in inherited:
                field.load_state_dict(inherited[key])
                continue
            source = self.fields[key]
            # Fit once per frame, irrespective of window overlap or padding.
            if source in self.cache:
                chunks = (self.cache[source],)
            else:
                chunks = self.episode_store.iter_chunks(source, self.episode_mask)
            # Preserve structured fields (e.g. five fingertips), pool cloud points across frames.
            values = (torch.as_tensor(chunk).reshape(-1, *field.scale.shape) for chunk in chunks)
            fit = normalizer.fitters[key]
            scale, offset = fit(map(rebase_eef_rotvec, values) if key == "action" and center_rotvec else values)
            field.scale.copy_(scale)
            field.offset.copy_(offset)
            if source == "action_ee":
                # The 6D rotation is already expressed in a fixed coordinate system.
                field.scale[3:9] = 1
                field.offset[3:9] = 0
        normalizer.validate()

    def read_windows(self, indices: np.ndarray, keys=None) -> tuple[dict, WindowFrames]:
        """Gather observations and targets once with shared, episode-local padding."""
        indices = indices[:, None]
        if (indices < 0).any():
            raise IndexError("Negative window indices would silently pad the first episode")
        episode = np.searchsorted(self.window_offsets[1:], indices, side="right")
        local = indices - self.window_offsets[episode] + self.frame_offsets
        lengths = self.lengths[episode]
        valid = (local >= 0) & (local < lengths)
        np.clip(local, 0, lengths - 1, out=local)
        packed = self.packed_starts[episode] + local
        batch = {}
        if keys is None:
            keys = self.episode_store.data
        for key in keys:
            length = None if key == self.action_key else self.n_obs_steps
            if key in self.cache:
                batch[key] = self.cache[key][packed[:, :length]]
            else:
                rows = self.starts[episode] + local[:, :length]
                batch[key] = self.episode_store.read_rows(key, rows)
        return batch, WindowFrames(episode[:, 0], local, packed, valid)
