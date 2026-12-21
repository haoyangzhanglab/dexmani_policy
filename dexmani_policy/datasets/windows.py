"""Fixed-length windows with episode-local padding and aligned observation prefixes."""

import numpy as np
import torch
from torch.utils.data import Dataset

from dexmani_policy.common.actions import action_window, validate_action_steps, validate_control_dt
from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.observations import dexjoco_observation_processing
from dexmani_policy.common.rotation import rebase_eef_rotvec
from dexmani_policy.common.runtime import map_dict
from dexmani_policy.common.validation import positive_float
from dexmani_policy.datasets.episodes import EpisodeStore


def minimum_frames(cfg, mask_action_padding=False):
    """A masked loss only needs the current target. Otherwise allow at most n_action_steps - 1 padded steps."""
    _, future = action_window(cfg["horizon"], cfg["n_obs_steps"])
    executed = validate_action_steps(cfg["n_action_steps"], future)
    return 1 if mask_action_padding else future - executed + 1


class EpisodeWindowDataset(Dataset):
    """Split by source and align each window at the last observation, time t.

    Observations and actions both start at t - n_obs_steps + 1. Only actions
    extend to the full horizon. Pad with the first or last frame of this episode.
    """

    sensor_modalities: list[str] | tuple[str, ...]

    def __init__(self, store: EpisodeStore, cfg: dict, *, mask_action_padding=False, evaluation=False):
        store.validate_task(cfg["task_name"])
        data = cfg["dataset"]
        min_frames = minimum_frames(cfg, mask_action_padding)
        self.episode_store = store
        self.action_key = cfg.get("action_key")
        self.mask_action_padding = mask_action_padding
        self.fields = {key: key for key in self.sensor_modalities}
        if self.action_key is None:
            horizon = self.n_obs_steps = data["history_steps"]
        else:
            horizon, self.n_obs_steps = cfg["horizon"], cfg["n_obs_steps"]
            self.fields["action"] = self.action_key
        self.shape_meta = {key: list(store.frame_shapes[source]) for key, source in self.fields.items()}
        self.frame_offsets = np.arange(horizon) - (self.n_obs_steps - 1)
        if evaluation:
            self.episode_mask = store.episode_lengths >= min_frames
        else:
            self.episode_mask, self.train_ids, self.validation_ids = store.split(data, min_frames)
            self.cache_keys = [key for key in store.data if key not in data["stream_fields"]]
        self.starts = store.episode_starts[self.episode_mask]
        self.lengths = store.episode_lengths[self.episode_mask]
        self.packed_starts = self.lengths.cumsum() - self.lengths
        # Observation-only pretraining uses every frame in each eligible segment.
        counts = self.lengths if self.action_key is None else self.lengths - min_frames + 1
        self.window_offsets = np.r_[0, counts.cumsum()]
        self.cache: dict[str, np.ndarray] = {}

    def cache_episodes(self):
        """Pack the training split after checking the prior or checkpoint, before workers fork."""
        store = self.episode_store
        self.cache = {key: store.read_episodes(key, self.episode_mask) for key in self.cache_keys}

    def __len__(self):
        return int(self.window_offsets[-1])

    def __getitem__(self, index):
        """The sampler supplies a batch. A scalar fetches one example for inspection."""
        if isinstance(index, tuple):
            return self.window_batch(*index)
        indices = np.asarray(index, dtype=np.int64)
        if (indices < 0).any():
            raise IndexError("Negative window indices would silently pad the first episode")
        result = self.window_batch(indices.reshape(-1), None)
        return map_dict(result, lambda x: x[0]) if indices.ndim == 0 else result

    def window_batch(self, indices, epoch_key):
        raise NotImplementedError

    def prepare_training(self, cfg, *, resume):
        """Bind the training split to a new run or verify it before restoring cached frames."""
        store = self.episode_store
        cfg["zarr_path"] = store.path
        attrs = store.attrs
        windows: dict = {"episodes": store.episode_ranges(self.episode_mask), "num_windows": len(self)}
        if store.source_ranges is not None:
            windows.update(supervision=attrs["supervision"], holdout_ids=sorted(attrs.get("holdout_ids", ())))
            selected = np.flatnonzero(self.episode_mask)
            for name in {attrs["source_episodes"][i] for i in selected}:
                source = attrs["source_metadata"][name]
                used = {k: v for k, v in source.get("annotations", {}).items() if k in store.data}
                if used:
                    windows.setdefault("annotations", {})[source["episode_id"]] = used

        metadata: dict = {
            "training_windows": windows, "validation_ids": self.validation_ids, "shape_meta": self.shape_meta,
        }
        if self.action_key is not None:
            metadata["control_dt_s"] = positive_float(attrs["dt"], "dataset dt")

        if self.action_key == "action_rotvec":
            metadata["data_processing"] = dexjoco_observation_processing(
                attrs["data_processing"], self.sensor_modalities,
            )
            metadata["train_group"] = store.dexjoco_group
        else:
            processing = attrs.get("data_processing") or {}
            metadata["data_processing"] = {k: processing[k] for k in self.fields.values() if k in processing} or None
        if resume:
            for key, value in metadata.items():
                if key == "control_dt_s":
                    validate_control_dt(value, cfg[key])
                elif cfg[key] != value:
                    raise ValueError(f"Dataset or sampling differs from the checkpoint: {key}")
            self.cache_episodes()
        else:
            cfg.update(metadata)
            cfg["normalization"] = {key: cfg["normalization"][key] for key in self.shape_meta}

    def fit_normalizer(self, normalizer: LinearNormalizer, *, inherited=None, center_rotvec=False):
        """Load training frames once and fit only fields without pretrained coordinates."""
        self.cache_episodes()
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
        episode = np.searchsorted(self.window_offsets[1:], indices, side="right")
        local = indices - self.window_offsets[episode] + self.frame_offsets
        lengths = self.lengths[episode]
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
        return batch, local, valid
