"""Teacher features, random distillation trajectories and grouped R3DP action windows."""

from math import prod
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from dexmani_policy.common.observations import PolicyBatch, observation_tensors
from dexmani_policy.common.validation import positive_int
from dexmani_policy.datasets.demo import DemoDataset
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.sequence import BatchIndex, SequenceDataset
from dexmani_policy.datasets.zarr_io import check_chunks, open_features, read_features
from dexmani_policy.models.obs.rgb.r3dp import GEOMETRY_DIM, VGGT_LAYERS, patch_grid


def feature_layout(store: EpisodeStore, rgb: dict[str, Any]) -> tuple[Path, tuple[int, ...], dict[str, Any]]:
    # Both training stages read RGB alongside the cached teacher patches.
    check_chunks(store.data["rgb"], store.path)
    source = Path(store.path)
    path = source.parent / "r3dp" / source.name
    patches = prod(patch_grid(rgb["image_size"]))
    shape = (len(store.data["rgb"]), len(VGGT_LAYERS), patches, GEOMETRY_DIM)
    metadata = {
        "task_name": store.attrs["task_name"],
        "episodes": store.episode_ranges(),
        "source_shape": list(store.frame_shapes["rgb"]),
        "rgb": rgb,
        "layers": list(VGGT_LAYERS),
    }
    return path, shape, metadata


class TFPDataset(SequenceDataset[dict[str, Tensor]]):
    """Sample a fixed number of frames with independent random gaps within one demonstration."""

    sensor_modalities = ("rgb",)
    uses_control_dt = True

    def __init__(self, cfg: dict[str, Any]) -> None:
        store = EpisodeStore(cfg["zarr_path"], keys=self.sensor_modalities)
        super().__init__(store, cfg)
        self.rgb_config = cfg["policy"]["encoder"]["rgb"]
        self.max_gap = cfg["n_action_steps"]
        if np.any(self.lengths <= (self.n_obs_steps - 1) * self.max_gap):
            raise ValueError("Training demonstrations are too short for the maximum TFPNet history span")

    def cache_episodes(self) -> None:
        self.features = open_features(*feature_layout(self.episode_store, self.rgb_config))
        super().cache_episodes()

    def __getitem__(self, index: BatchIndex) -> dict[str, Tensor]:
        indices, epoch_key = index
        episodes = np.searchsorted(self.window_offsets[1:], indices, side="right")
        offsets = np.zeros((len(indices), self.n_obs_steps), dtype=np.int64)
        # Seed by epoch and index. Draw the gaps first so the entire sequence fits in the episode.
        for row, seed, length in zip(offsets, indices.astype(np.uint64) ^ epoch_key, self.lengths[episodes]):
            rng = np.random.default_rng(seed)
            row[1:] = rng.integers(1, self.max_gap + 1, size=self.n_obs_steps - 1).cumsum()
            row += rng.integers(length - row[-1])

        rows = self.starts[episodes, None] + offsets
        if "rgb" in self.cache:
            frames = self.cache["rgb"][self.packed_starts[episodes, None] + offsets]
        else:
            frames = self.episode_store.read_rows("rgb", rows)
        batch = observation_tensors({"rgb": frames}, self.rgb_config)
        batch["teacher"] = read_features(self.features, rows.ravel()).unflatten(0, rows.shape)
        return batch


class R3DPDataset(DemoDataset):
    """Group consecutive policy windows spaced by the execution stride within each episode."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__(cfg)
        if self.augmentations or self.rgb_color_aug is not None:
            raise ValueError("R3DP cached geometry requires unaugmented observations")

        size = positive_int(cfg["dataset"]["sequence_length"], "dataset.sequence_length")
        self.offsets = np.arange(size) * cfg["n_action_steps"]
        counts = np.diff(self.window_offsets) - self.offsets[-1]
        if np.any(counts <= 0):
            raise ValueError("Training demonstrations are too short for a complete R3DP action group")

        self.window_offsets = np.r_[0, counts.cumsum()]

    def cache_episodes(self) -> None:
        self.features = open_features(*feature_layout(self.episode_store, self.rgb_config))
        super().cache_episodes()

    def __getitem__(self, index: BatchIndex) -> PolicyBatch:
        indices, _ = index
        episodes, current = self.locate_windows(indices)
        windows = current[:, None] + self.offsets
        batch, _, _ = self.gather_windows(episodes.repeat(len(self.offsets)), windows.ravel())
        actions = torch.from_numpy(batch.pop(self.action_key))
        obs = observation_tensors(batch, self.rgb_config)
        anchors = self.starts[episodes] + current
        obs["history"] = read_features(self.features, anchors)
        return {"obs": obs, "action": actions}
