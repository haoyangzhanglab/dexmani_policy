"""Policy observations and aligned action chunks from demonstration windows."""

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from dexmani_policy.common.observations import observation_tensors
from dexmani_policy.datasets.augmentation import augment_windows, build_augmentations
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.windows import EpisodeWindowDataset


class DemonstrationDataset(EpisodeWindowDataset):
    def __init__(
        self, zarr_path: str | Path, *, sensor_modalities: list[str], action_key: str,
        augmentation_cfg: dict | None = None,
        rgb_preprocess_size: Sequence[int] | None = None, rgb_resize_with_pad: bool = False,
        rgb_random_crop_size: Sequence[int] | float | None = None,
        rgb_color_aug: Callable[[torch.Tensor], torch.Tensor] | None = None,
        pc_dim: int | None = None, point_cloud_key: str = "point_cloud", **window,
    ) -> None:
        self.rgb_options = {
            "resize_hw": rgb_preprocess_size, "resize_with_pad": rgb_resize_with_pad,
            "crop_hw": rgb_random_crop_size, "color_augmentation": rgb_color_aug,
        }
        self.sensor_modalities = sensor_modalities
        store = EpisodeStore(
            zarr_path, keys=(*sensor_modalities, action_key), pc_dim=pc_dim, point_cloud_key=point_cloud_key,
        )
        # DexManiSim exports action_ee alongside the original joint demonstrations.
        action_space = "eef_rotvec" if action_key == "action_rotvec" else "joint"
        if store.attrs["action_space"] != action_space:
            raise ValueError(f"Dataset action_space must be {action_space} for {action_key}")
        # DexManiSim omits this attribute. DexJoCo records it explicitly.
        timing = store.attrs.get("observation_timing", "before_action" if action_space == "joint" else None)
        if timing != "before_action":
            raise ValueError(f"Expected observations before the corresponding action, got observation_timing={timing!r}")

        self.augmentations = build_augmentations(augmentation_cfg or {}, store.frame_shapes)
        self.has_random_augmentation = bool(self.augmentations) or (
            "rgb" in sensor_modalities and (rgb_random_crop_size is not None or rgb_color_aug is not None)
        )

        super().__init__(store, action_key=action_key, **window)

    def get_batch(self, index):
        indices, epoch_key = index if isinstance(index, tuple) else (index, None)
        batch, valid, _ = self.read_windows(indices)
        actions = torch.from_numpy(batch.pop(self.action_key))
        seeds = None
        if self.has_random_augmentation:
            # Worker assignment and batch size must not affect a window's augmentation.
            seeds = [None] * len(indices) if epoch_key is None else (indices.astype(np.uint64) ^ epoch_key).tolist()
            if self.augmentations:
                augment_windows(batch, self.augmentations, seeds)
        obs = observation_tensors(batch, seeds=seeds, **self.rgb_options)
        result = {"obs": obs, "action": actions}
        if valid is not None:
            result["action_valid"] = torch.from_numpy(valid)
        return result
