"""Fixed-length windows with episode-local padding and aligned observation prefixes."""

from copy import copy

import numpy as np
import torch
from torch.utils.data import Dataset

from dexmani_policy.common.actions import action_window, validate_action_steps
from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.observations import dexjoco_observation_processing
from dexmani_policy.common.rotation import rebase_eef_rotvec
from dexmani_policy.common.runtime import map_dict
from dexmani_policy.common.validation import positive_float
from dexmani_policy.datasets.episodes import EpisodeStore


def minimum_frames(horizon, n_obs_steps, n_action_steps, mask_action_padding=False):
    """A masked loss only needs the current target. Otherwise allow at most n_action_steps - 1 padded steps."""
    _, future = action_window(horizon, n_obs_steps)
    validate_action_steps(n_action_steps, future)
    return 1 if mask_action_padding else future - n_action_steps + 1


class EpisodeWindowDataset(Dataset):
    """Split by source and align each window at the last observation, time t.

    Observations and actions both start at t - n_obs_steps + 1. Only actions
    extend to the full horizon. Pad with the first or last frame of this episode.
    """

    sensor_modalities: list[str] | tuple[str, ...]

    def __init__(
        self, store: EpisodeStore, *, horizon: int, n_obs_steps: int, stream_fields,
        seed: int, val_episodes: int, max_train_episodes: int | None,
        action_key: str | None = None, n_action_steps: int = 1, mask_action_padding: bool = False, policy_window=None,
    ):
        self.episode_store = store
        self.n_obs_steps = n_obs_steps
        self.action_key = action_key
        self.return_action_mask = mask_action_padding
        self.fields = {key: key for key in self.sensor_modalities}
        if action_key is not None:
            self.fields["action"] = action_key
        self.shape_meta = {key: list(store.frame_shapes[source]) for key, source in self.fields.items()}
        self.min_frames = minimum_frames(horizon, n_obs_steps, n_action_steps, mask_action_padding)
        self.frame_offsets = np.arange(horizon) - (n_obs_steps - 1)
        self.cache_keys = [key for key in store.data if key not in stream_fields]
        # CordViP filters real segments by the policy window but pretrains on every frame in them.
        split_min_frames = 1
        if store.source_ranges is not None:
            split_min_frames = minimum_frames(**policy_window) if policy_window else self.min_frames
        train_mask, self.val_mask, self.sources = store.split(
            seed=seed, val_episodes=val_episodes, max_train_episodes=max_train_episodes,
            min_frames=split_min_frames,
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
        validation.augment = False
        # Mark real targets for every policy without changing which windows are sampled.
        validation.return_action_mask = self.action_key is not None
        validation.select_episodes(self.val_mask)
        return validation

    def __len__(self):
        return int(self.window_offsets[-1])

    def __getitem__(self, index):
        """The sampler supplies a batch. A scalar fetches one example for inspection."""
        if isinstance(index, tuple):
            return self.window_batch(*index)
        indices = np.asarray(index, dtype=np.int64)
        result = self.window_batch(indices.reshape(-1), None)
        return map_dict(result, lambda x: x[0]) if indices.ndim == 0 else result

    def window_batch(self, indices, epoch_key):
        raise NotImplementedError

    def training_metadata(self):
        """Bind both splits to the actual source demonstrations and frame boundaries."""
        store = self.episode_store
        attrs = store.attrs
        windows: dict = {"episodes": store.episode_ranges(self.episode_mask), "num_windows": len(self)}
        if store.source_ranges is not None:
            windows.update(supervision=attrs["supervision"], holdout_ids=sorted(attrs.get("holdout_ids", ())))
            selected = np.flatnonzero(self.episode_mask | self.val_mask)
            for name in {attrs["source_episodes"][i] for i in selected}:
                source = attrs["source_metadata"][name]
                used = {k: v for k, v in source.get("annotations", {}).items() if k in store.data}
                if used:
                    windows.setdefault("annotations", {})[source["episode_id"]] = used

        metadata: dict = {"training_windows": windows, "shape_meta": self.shape_meta}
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

    def read_windows(self, indices: np.ndarray, keys=None):
        """Gather fields and return clipped episode indices and the optional unpadded target mask."""
        indices = indices[:, None]
        if (indices < 0).any():
            raise IndexError("Negative window indices would silently pad the first episode")
        episode = np.searchsorted(self.window_offsets[1:], indices, side="right")
        local = indices - self.window_offsets[episode] + self.frame_offsets
        lengths = self.lengths[episode]
        valid = (local >= 0) & (local < lengths) if self.return_action_mask else None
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
        return batch, local, valid
