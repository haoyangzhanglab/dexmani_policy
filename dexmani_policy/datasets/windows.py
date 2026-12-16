"""Fixed-length windows with episode-local padding and aligned observation prefixes."""

import numpy as np
import torch
from torch.utils.data import Dataset

from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.observations import dexjoco_observation_processing
from dexmani_policy.common.rotation import rebase_eef_rotvec
from dexmani_policy.common.runtime import map_dict
from dexmani_policy.common.validation import positive_float
from dexmani_policy.datasets.episodes import EpisodeStore


class EpisodeWindowDataset(Dataset):
    """Split by source and align each window at the last observation, time t.

    Observations and actions both start at t - n_obs_steps + 1. Only actions
    extend to the full horizon. Pad with the first or last frame of this episode.
    """

    sensor_modalities: list[str] | tuple[str, ...]

    def __init__(
        self, store: EpisodeStore, *, horizon: int, n_obs_steps: int, stream_fields,
        seed: int, val_episodes: int, max_train_episodes: int | None,
        action_key: str | None = None, n_action_steps: int = 1, mask_action_padding: bool = False,
    ):
        self.episode_store = store
        self.n_obs_steps = n_obs_steps
        self.action_key = action_key
        self.mask_action_padding = mask_action_padding
        self.fields = {key: key for key in self.sensor_modalities}
        if action_key is not None:
            self.fields["action"] = action_key
        self.shape_meta = {key: list(store.frame_shapes[source]) for key, source in self.fields.items()}
        pad_before, pad_after = n_obs_steps - 1, n_action_steps - 1
        self.min_frames = horizon - pad_before - pad_after
        self.frame_offsets = np.arange(horizon) - pad_before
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
        self.window_offsets = np.r_[0, counts.cumsum()]
        self.cache = {key: store.read_episodes(key, mask) for key in self.cache_keys}

    def __len__(self):
        return int(self.window_offsets[-1])

    def __getitem__(self, index):
        """The sampler supplies a batch. A scalar fetches one example for inspection."""
        if np.isscalar(index):
            return map_dict(self.get_batch([index]), lambda x: x[0])
        if isinstance(index, tuple):
            indices, epoch_key = index
            # Per-window randomness is independent of worker assignment and batch size.
            seeds = (indices.astype(np.uint64) ^ epoch_key).tolist()
            return self.get_batch(indices, seeds)
        return self.get_batch(index)

    def training_metadata(self):
        """Describe the actual training windows independently of the requested split."""
        store = self.episode_store
        attrs = store.attrs
        episodes = [
            [store.episode_ids[i], int(store.episode_starts[i]), int(store.episode_ends[i])]
            for i in np.flatnonzero(self.episode_mask)
        ]
        windows = {"episodes": episodes, "num_windows": len(self)}
        metadata: dict = {"training_windows": windows, "shape_meta": self.shape_meta}
        if self.action_key is None:
            metadata["training_data"] = self.sources
        else:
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

    def read_windows(self, indices, keys=None):
        """Return raw windows, optional action validity and episode-local observation indices."""
        indices = np.asarray(indices, dtype=np.int64)[:, None]
        if (indices < 0).any():
            raise IndexError("Negative window indices would silently pad the first episode")
        episode = np.searchsorted(self.window_offsets[1:], indices, side="right")
        lengths = self.lengths[episode]
        local = indices - self.window_offsets[episode] + self.frame_offsets
        valid = (local >= 0) & (local < lengths) if self.mask_action_padding else None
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
        return batch, valid, local[:, :self.n_obs_steps]
