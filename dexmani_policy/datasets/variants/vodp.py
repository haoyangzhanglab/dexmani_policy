"""VO-DP action windows with cached features indexed by source frame."""

from math import prod
from pathlib import Path
from typing import Any

import torch

from dexmani_policy.common.observations import PolicyBatch
from dexmani_policy.datasets.demo import DemoDataset
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.sequence import BatchIndex
from dexmani_policy.datasets.zarr_io import open_features, read_features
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

    metadata = {"task_name": store.attrs["task_name"], "episodes": store.episode_ranges(), "rgb": rgb}
    return path, shape, metadata


class VODPDataset(DemoDataset):
    """Train on cached patches while keeping RGB in the deployment sensor layout."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__(cfg)
        if self.augmentations or self.rgb_color_aug is not None:
            raise ValueError("VO-DP requires dataset.augmentation_cfg and dataset.rgb_color_aug to be disabled")

        self.state_key = cfg["policy"]["encoder"]["state_key"]

    def cache_episodes(self) -> None:
        self.features = open_features(*feature_layout(self.episode_store, self.rgb_config))
        super().cache_episodes()

    def __getitem__(self, index: BatchIndex) -> PolicyBatch:
        indices, _ = index
        episodes, current = self.locate_windows(indices)
        batch, _, _ = self.gather_windows(episodes, current, keys=(self.state_key, self.action_key))

        rows = self.starts[episodes] + current
        return {
            "obs": {
                self.state_key: torch.from_numpy(batch[self.state_key]),
                "features": read_features(self.features, rows)[:, None],
            },
            "action": torch.from_numpy(batch[self.action_key]),
        }
