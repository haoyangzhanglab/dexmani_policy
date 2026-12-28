"""VO-DP action windows with cached features indexed by source frame."""

from math import prod
from pathlib import Path
from typing import Any

import numpy as np
import torch
import zarr

from dexmani_policy.common.observations import PolicyBatch
from dexmani_policy.datasets.demo import DemoDataset
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.sequence import BatchIndex
from dexmani_policy.datasets.zarr_io import check_chunks, read_features
from dexmani_policy.models.obs.rgb.vodp import FEATURE_DIM, patch_grid


def feature_layout(store: EpisodeStore, rgb: dict[str, Any]) -> tuple[Path, tuple[int, ...], dict[str, Any]]:
    """Describe the full cache so different training splits can share it."""
    if list(store.frame_shapes["rgb"][:2]) != rgb["image_size"]:
        raise ValueError("VO-DP requires the configured RGB resolution in the demonstrations")

    source = Path(store.path)
    path = source.parent / "vodp" / source.name
    num_frames = len(store.data["rgb"])
    num_patches = prod(patch_grid(rgb["image_size"]))
    shape = (num_frames, 2, num_patches, FEATURE_DIM)

    all_episodes = np.ones_like(store.episode_lengths, dtype=bool)
    episodes = store.episode_ranges(all_episodes)
    metadata = {"task_name": store.attrs["task_name"], "episodes": episodes, "rgb": rgb}
    return path, shape, metadata


def open_features(path: Path, shape: tuple[int, ...], metadata: dict[str, Any]) -> zarr.Array:
    group = zarr.open_group(path, mode="r")
    features = group["features"]
    if group.attrs.asdict() != metadata or features.shape != shape or features.dtype != np.float16:
        raise ValueError(f"VO-DP features do not match the demonstrations or extraction settings: {path}")

    check_chunks(features, path)
    return features


class VODPDataset(DemoDataset):
    """Train on cached patches while keeping RGB in the deployment sensor layout."""

    def __init__(self, cfg: dict[str, Any], *, mask_action_padding: bool = False) -> None:
        super().__init__(cfg, mask_action_padding=mask_action_padding)
        if self.augmentations or self.rgb_color_aug is not None:
            raise ValueError("VO-DP requires dataset.augmentation_cfg and dataset.rgb_color_aug to be disabled")

        self.state_key = cfg["policy"]["encoder"]["state_key"]

        # Training packs selected episodes, but the cache retains the original frame numbers.
        frame_mask = np.repeat(self.episode_mask, self.episode_store.episode_lengths)
        self.source_rows = np.flatnonzero(frame_mask)

    def cache_episodes(self) -> None:
        path, shape, metadata = feature_layout(self.episode_store, self.rgb_config)
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run python -m dexmani_policy.datasets.preprocess.vodp for this task and RGB setup."
            )
        self.features = open_features(path, shape, metadata)
        super().cache_episodes()

    def __getitem__(self, index: BatchIndex) -> PolicyBatch:
        indices, _ = index
        batch, packed_rows, _ = self.read_sequences(indices, keys=(self.state_key, self.action_key))

        rows = self.source_rows[packed_rows[:, 0]]
        return {
            "obs": {
                self.state_key: torch.from_numpy(batch[self.state_key]),
                "features": read_features(self.features, rows)[:, None],
            },
            "action": torch.from_numpy(batch[self.action_key]),
        }
