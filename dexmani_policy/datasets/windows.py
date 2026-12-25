"""Fixed-length windows with episode-local padding and aligned observation prefixes."""

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

from dexmani_policy.common.actions import action_window, validate_action_steps, validate_control_dt
from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.observations import CordViPBatch, PolicyBatch, dexjoco_observation_processing
from dexmani_policy.common.rotation import rebase_eef_rotvec
from dexmani_policy.common.validation import positive_float
from dexmani_policy.datasets.episodes import EpisodeStore

WindowIndex = tuple[NDArray[np.int64], np.uint64]


def minimum_frames(cfg: dict[str, Any], mask_action_padding: bool = False) -> int:
    """A masked loss only needs the current target. Otherwise allow at most n_action_steps - 1 padded steps."""
    _, future = action_window(cfg["horizon"], cfg["n_obs_steps"])
    executed = validate_action_steps(cfg["n_action_steps"], future)
    return 1 if mask_action_padding else future - executed + 1


class EpisodeWindowDataset(Dataset[PolicyBatch | CordViPBatch]):
    """Split by source and align each window at the last observation, time t.

    Observations and actions both start at t - n_obs_steps + 1. Only actions
    extend to the full horizon. Pad with the first or last frame of this episode.
    The loader indexes a whole batch with (window indices, epoch key).
    """

    sensor_modalities: list[str] | tuple[str, ...]
    action_key: str | None = None

    def __init__(self, store: EpisodeStore, cfg: dict[str, Any], *, mask_action_padding: bool = False) -> None:
        store.validate_task(cfg["task_name"])
        data = cfg["dataset"]
        min_frames = minimum_frames(cfg, mask_action_padding)
        self.episode_store = store
        self.mask_action_padding = mask_action_padding
        self.field_sources = {key: key for key in self.sensor_modalities}
        if self.action_key is None:
            horizon = self.n_obs_steps = data["history_steps"]
        else:
            horizon, self.n_obs_steps = cfg["horizon"], cfg["n_obs_steps"]
            self.field_sources["action"] = self.action_key
        self.shape_meta = {key: list(store.frame_shapes[source]) for key, source in self.field_sources.items()}
        self.frame_offsets = np.arange(horizon) - (self.n_obs_steps - 1)
        self.episode_mask, self.train_ids, self.validation_ids = store.split(data, min_frames)
        self.cache_keys = [key for key in store.data if key not in data["stream_fields"]]
        self.starts = store.episode_offsets[:-1][self.episode_mask]
        self.lengths = store.episode_lengths[self.episode_mask]
        self.packed_starts = self.lengths.cumsum() - self.lengths
        # Observation-only pretraining uses every frame in each eligible segment.
        counts = self.lengths if self.action_key is None else self.lengths - min_frames + 1
        self.window_offsets = np.r_[0, counts.cumsum()]
        self.cache: dict[str, NDArray[Any]] = {}

    def cache_episodes(self) -> None:
        """Pack the training split after checking the prior or checkpoint, before workers fork."""
        store = self.episode_store
        self.cache = {key: store.read_episodes(key, self.episode_mask) for key in self.cache_keys}

    def __len__(self) -> int:
        return int(self.window_offsets[-1])

    def prepare_training(self, cfg: dict[str, Any], *, resume: bool) -> None:
        """Bind the training split to a new run or verify it before restoring cached frames."""
        store = self.episode_store
        cfg["zarr_path"] = store.path
        metadata: dict[str, Any] = {
            "training_windows": store.training_windows(self.episode_mask, len(self)),
            "validation_ids": self.validation_ids,
            "shape_meta": self.shape_meta,
        }
        if self.action_key is not None:
            metadata["control_dt_s"] = positive_float(store.attrs["dt"], "dataset dt")

        if self.action_key == "action_rotvec":
            metadata["data_processing"] = dexjoco_observation_processing(store.processing, self.sensor_modalities)
            metadata["train_group"] = store.dexjoco_group
        else:
            sources = self.field_sources.values()
            metadata["data_processing"] = {k: store.processing[k] for k in sources if k in store.processing} or None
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

    def fit_normalizer(
        self,
        normalizer: LinearNormalizer,
        *,
        inherited: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
        center_rotvec: bool = False,
    ) -> None:
        """Load training frames once and fit only fields without pretrained coordinates."""
        self.cache_episodes()
        inherited = inherited or {}
        for key, field in normalizer.items():
            if key in inherited:
                field.load_state_dict(inherited[key])
                continue
            source = self.field_sources[key]
            # Fit once per frame, irrespective of window overlap or padding.
            chunks: Iterable[NDArray[Any]]
            if source in self.cache:
                chunks = (self.cache[source],)
            else:
                chunks = self.episode_store.iter_chunks(source, self.episode_mask)
            values = (torch.from_numpy(chunk).flatten(0, -2) for chunk in chunks)
            fit = normalizer.fitters[key]
            scale, offset = fit(map(rebase_eef_rotvec, values) if key == "action" and center_rotvec else values)
            field.scale.copy_(scale)
            field.offset.copy_(offset)
            if source == "action_ee":
                # The 6D rotation is already expressed in a fixed coordinate system.
                field.scale[3:9] = 1
                field.offset[3:9] = 0
        normalizer.validate()

    def read_windows(
        self, indices: NDArray[np.int64], keys: Iterable[str] | None = None
    ) -> tuple[dict[str, NDArray[Any]], NDArray[np.int64], NDArray[np.bool_] | None]:
        """Gather windows without crossing episode boundaries.

        Args:
            indices: Flat window indices within the selected training split.
            keys: Subset of stored fields. Latent scaling only needs the actions.

        Returns:
            Field arrays, clipped frame indices within each episode, and the
            optional validity mask computed before padding. Observations stop
            at the current frame while actions span the full horizon.
        """
        indices = indices[:, None]
        episode = np.searchsorted(self.window_offsets[1:], indices, side="right")
        local = indices - self.window_offsets[episode] + self.frame_offsets
        lengths = self.lengths[episode]
        valid = (local >= 0) & (local < lengths) if self.mask_action_padding else None
        np.clip(local, 0, lengths - 1, out=local)
        store = self.episode_store
        # Cached episodes are contiguous. Streamed fields retain the original Zarr offsets.
        packed = rows = None
        batch = {}
        fields = store.data if keys is None else keys
        for key in fields:
            length = None if key == self.action_key else self.n_obs_steps
            if key in self.cache:
                if packed is None:
                    packed = self.packed_starts[episode] + local
                batch[key] = self.cache[key][packed[:, :length]]
            else:
                if rows is None:
                    rows = self.starts[episode] + local
                batch[key] = store.read_rows(key, rows[:, :length])
        return batch, local, valid
