"""Fixed-length sequences with episode-local padding and aligned observation prefixes."""

from collections.abc import Iterable, Iterator, Mapping
from typing import Any, TypeVar

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import Dataset

from dexmani_policy.common.actions import action_window, validate_action_steps, validate_control_dt
from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.observations import dexjoco_observation_processing
from dexmani_policy.common.rotation import rebase_eef_rotvec
from dexmani_policy.common.validation import positive_float
from dexmani_policy.datasets.episodes import EpisodeStore

Batch = TypeVar("Batch")
BatchIndex = tuple[NDArray[np.int64], np.uint64]  # Sample indices and the epoch's random key.


def min_episode_len(cfg: dict[str, Any], *, mask_action_padding: bool = False) -> int:
    """Count the real targets needed by one policy window."""
    _, future_steps = action_window(cfg["horizon"], cfg["n_obs_steps"])
    action_steps = validate_action_steps(cfg["n_action_steps"], future_steps)
    # Masked losses need only the current target. Otherwise pad at most action_steps - 1 actions.
    return 1 if mask_action_padding else future_steps - action_steps + 1


class SequenceDataset(Dataset[Batch]):
    """Align the current action with the last observation at index n_obs_steps - 1.

    Pad only within each episode. Batch indexing lets overlapping windows share Zarr reads.
    """

    sensor_modalities: list[str] | tuple[str, ...]
    action_key: str | None = None
    uses_control_dt = False

    def __init__(self, store: EpisodeStore, cfg: dict[str, Any], *, mask_action_padding: bool = False) -> None:
        store.validate_task(cfg["task_name"])
        data = cfg["dataset"]
        self.episode_store = store
        self.mask_action_padding = mask_action_padding

        self.field_sources = {key: key for key in self.sensor_modalities}
        if self.action_key is not None:
            self.field_sources["action"] = self.action_key
        self.shape_meta = {key: list(store.frame_shapes[source]) for key, source in self.field_sources.items()}

        min_frames = min_episode_len(cfg, mask_action_padding=mask_action_padding)
        self.episode_mask, self.train_ids, self.validation_ids = store.split(data, min_frames)
        self.uncached_fields = set(data["stream_fields"])

        # Source offsets include excluded episodes. Packed offsets count only selected frames.
        self.starts = store.episode_offsets[:-1][self.episode_mask]
        self.lengths = store.episode_lengths[self.episode_mask]
        self.packed_starts = np.r_[0, self.lengths[:-1].cumsum()]

        if self.action_key is None:
            # Each eligible frame contributes one sample index. The pretraining task selects its history.
            horizon = self.n_obs_steps = data["history_steps"]
            window_counts = self.lengths
        else:
            horizon = cfg["horizon"]
            self.n_obs_steps = cfg["n_obs_steps"]
            window_counts = self.lengths - min_frames + 1

        self.frame_offsets = np.arange(horizon) - (self.n_obs_steps - 1)
        self.window_offsets = np.r_[0, window_counts.cumsum()]
        self.cache: dict[str, NDArray[Any]] = {}

    def cache_episodes(self) -> None:
        """Pack the training split after checking the prior or checkpoint, before workers fork."""
        store = self.episode_store
        self.cache = {
            key: store.read_episodes(key, self.episode_mask) for key in store.data if key not in self.uncached_fields
        }

    def __len__(self) -> int:
        return int(self.window_offsets[-1])

    def locate_windows(self, indices: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Map sample indices to selected episodes and their local current frames."""
        episodes = np.searchsorted(self.window_offsets[1:], indices, side="right")
        return episodes, indices - self.window_offsets[episodes]

    def read_sequences(
        self, indices: NDArray[np.int64], keys: Iterable[str] | None = None
    ) -> tuple[dict[str, NDArray[Any]], NDArray[np.int64], NDArray[np.bool_] | None]:
        return self.gather_windows(*self.locate_windows(indices), keys=keys)

    def gather_windows(
        self, episodes: NDArray[np.int64], current: NDArray[np.int64], keys: Iterable[str] | None = None
    ) -> tuple[dict[str, NDArray[Any]], NDArray[np.int64], NDArray[np.bool_] | None]:
        """Return aligned windows, packed frame indices and the pre-padding action mask."""
        local_frames = current[:, None] + self.frame_offsets
        lengths = self.lengths[episodes, None]

        # Mark real targets before clipping turns padding into repeated boundary frames.
        action_valid = None
        if self.mask_action_padding:
            action_valid = (local_frames >= 0) & (local_frames < lengths)
        np.clip(local_frames, 0, lengths - 1, out=local_frames)

        packed_rows = self.packed_starts[episodes, None] + local_frames
        batch = {}
        store = self.episode_store
        fields = store.data if keys is None else keys

        # Only the action target may extend beyond the last observation.
        for key in fields:
            frame_stop = None if key == self.action_key else self.n_obs_steps
            if key in self.cache:
                batch[key] = np.take(self.cache[key], packed_rows[:, :frame_stop], axis=0)
            else:
                store_rows = self.starts[episodes, None] + local_frames[:, :frame_stop]
                batch[key] = store.read_rows(key, store_rows)

        return batch, packed_rows, action_valid

    def bind_config(self, cfg: dict[str, Any], *, resume: bool) -> None:
        """Record the split for a new run or verify it before loading frames on resume."""
        store = self.episode_store
        cfg["zarr_path"] = store.path
        metadata: dict[str, Any] = {
            "training_windows": store.training_windows(self.episode_mask, len(self)),
            "validation_ids": self.validation_ids,
            "shape_meta": self.shape_meta,
        }
        if self.uses_control_dt:
            metadata["control_dt_s"] = positive_float(store.attrs["dt"], "dataset dt")

        if self.action_key == "action_rotvec":
            metadata["data_processing"] = dexjoco_observation_processing(store.processing, self.sensor_modalities)
            metadata["train_group"] = store.dexjoco_group
        else:
            sources = self.field_sources.values()
            metadata["data_processing"] = {key: store.processing[key] for key in sources if key in store.processing}

        if not resume:
            cfg.update(metadata)
            return

        for key, value in metadata.items():
            if key == "control_dt_s":
                validate_control_dt(value, cfg[key])
            elif cfg[key] != value:
                raise ValueError(f"Dataset or sampling differs from the checkpoint: {key}")
        self.cache_episodes()

    def normalization_chunks(self, source: str) -> Iterator[Tensor]:
        """Use each training frame once, independent of window overlap and padding."""
        chunks: Iterable[NDArray[Any]]
        if source in self.cache:
            chunks = (self.cache[source],)
        else:
            chunks = self.episode_store.iter_chunks(source, self.episode_mask)

        # Each point contributes a sample to the per-channel statistics.
        return (torch.from_numpy(chunk).flatten(0, -2) for chunk in chunks)

    def fit_normalizer(
        self,
        normalizer: LinearNormalizer,
        *,
        inherited: Mapping[str, Mapping[str, Tensor]] | None = None,
        center_rotvec: bool = False,
    ) -> None:
        """Fit statistics on the training split, keeping any inherited transforms."""
        self.cache_episodes()
        inherited = inherited or {}
        for key, field in normalizer.items():
            if key in inherited:
                field.load_state_dict(inherited[key])
                continue

            source = self.field_sources[key]
            values = self.normalization_chunks(source)
            if key == "action" and center_rotvec:
                values = map(rebase_eef_rotvec, values)

            scale, offset = normalizer.fitters[key](values)
            field.scale.copy_(scale)
            field.offset.copy_(offset)
            if source == "action_ee":
                # The 6D rotation is already expressed in a fixed coordinate system.
                field.scale[3:9] = 1
                field.offset[3:9] = 0

        normalizer.validate()
