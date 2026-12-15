"""Policy observations and aligned action chunks from demonstration windows."""

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from dexmani_policy.common.camera import preprocess_rgb
from dexmani_policy.datasets.augmentation import augment_windows, build_augmentations
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.windows import EpisodeWindowDataset


class DemonstrationDataset(EpisodeWindowDataset):
    def __init__(
        self, zarr_path: str | Path, *, sensor_modalities: list[str],
        horizon: int, n_obs_steps: int, n_action_steps: int,
        action_key: str, mask_action_padding: bool = False,
        seed: int = 42, val_episodes: int = 0, max_train_episodes: int | None = None,
        stream_fields: Sequence[str] = ("rgb",), augmentation_cfg: dict | None = None,
        rgb_preprocess_size: Sequence[int] | None = None, rgb_random_crop_size: Sequence[int] | None = None,
        rgb_color_aug: Callable[[torch.Tensor], torch.Tensor] | None = None,
        pc_dim: int | None = None, point_cloud_key: str = "point_cloud",
    ) -> None:
        self.rgb_preprocess_size = rgb_preprocess_size
        self.rgb_random_crop_size = rgb_random_crop_size
        self.rgb_color_aug = rgb_color_aug
        self.sensor_modalities = sensor_modalities
        store = EpisodeStore(
            zarr_path, keys=(*sensor_modalities, action_key), pc_dim=pc_dim, point_cloud_key=point_cloud_key,
        )
        # DexManiSim exports action_ee alongside the original joint demonstrations.
        action_space = "eef_rotvec" if action_key == "action_rotvec" else "joint"
        if store.attrs["action_space"] != action_space:
            raise ValueError(f"Dataset action_space must be {action_space} for {action_key}")
        if action_key == "action_rotvec" and store.attrs["observation_timing"] != "before_action":
            raise ValueError("DexJoCo requires observations recorded before the corresponding action")

        self.augmentations = build_augmentations(augmentation_cfg or {}, store.frame_shapes)
        self.has_random_augmentation = bool(self.augmentations) or (
            "rgb" in sensor_modalities and (rgb_random_crop_size is not None or rgb_color_aug is not None)
        )

        super().__init__(
            store, horizon, n_obs_steps=n_obs_steps, stream_fields=stream_fields,
            seed=seed, val_episodes=val_episodes, max_train_episodes=max_train_episodes,
            action_key=action_key, n_action_steps=n_action_steps, mask_action_padding=mask_action_padding,
        )

    def get_batch(self, indices):
        if isinstance(indices, tuple) and isinstance(indices[0], np.ndarray):
            # One seed per (epoch, window), independent of batch size and worker assignment.
            indices, epoch_key = indices
            seeds = (indices.astype(np.uint64) ^ epoch_key).tolist()
        else:
            seeds = [None] * len(indices) if self.has_random_augmentation else None
        batch, valid, _ = self.read_windows(indices)
        actions = torch.from_numpy(batch.pop(self.action_key))
        if self.augmentations:
            augment_windows(batch, self.augmentations, seeds)
        obs = {key: torch.from_numpy(values) for key, values in batch.items()}
        if "rgb" in obs:
            preprocess_rgb(
                obs, resize_hw=self.rgb_preprocess_size, crop_hw=self.rgb_random_crop_size,
                seeds=seeds, color_augmentation=self.rgb_color_aug,
            )
        result = {"obs": obs, "action": actions}
        if valid is not None:
            result["action_valid"] = torch.from_numpy(valid)
        return result
