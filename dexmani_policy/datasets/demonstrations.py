"""Policy observations and aligned action chunks from demonstration windows."""

from pathlib import Path

import numpy as np
import torch

from dexmani_policy.common.observations import observation_tensors
from dexmani_policy.datasets.augmentation import augment_windows, build_augmentations, build_rgb_augmentation
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.windows import EpisodeWindowDataset


class DemonstrationDataset(EpisodeWindowDataset):
    def __init__(
        self, zarr_path: str | Path, *, sensor_modalities: list[str], action_key: str,
        augmentation_cfg: dict | None = None,
        rgb_config: dict | None = None,
        rgb_color_aug: dict | None = None,
        pc_dim: int | None = None, point_cloud_key: str = "point_cloud", **window,
    ) -> None:
        if rgb_color_aug and "rgb" not in sensor_modalities:
            raise ValueError("dataset.rgb_color_aug requires RGB observations")
        self.rgb_config = rgb_config
        self.rgb_color_aug = build_rgb_augmentation(**rgb_color_aug) if rgb_color_aug else None
        self.sensor_modalities = sensor_modalities
        store = EpisodeStore(
            zarr_path, keys=(*sensor_modalities, action_key), pc_dim=pc_dim, point_cloud_key=point_cloud_key,
        )
        action_space = "eef_rotvec" if action_key == "action_rotvec" else "joint"
        if store.attrs["action_space"] != action_space:
            raise ValueError(f"Dataset action_space must be {action_space} for {action_key}")
        # DexManiSim omits this attribute. DexJoCo records it explicitly.
        timing = store.attrs.get("observation_timing", "before_action" if action_space == "joint" else None)
        if timing != "before_action":
            raise ValueError(f"Expected observations before the corresponding action, got observation_timing={timing!r}")

        self.augmentations = build_augmentations(store.frame_shapes, **(augmentation_cfg or {}))
        self.augment = bool(self.augmentations) or self.rgb_color_aug is not None
        super().__init__(store, action_key=action_key, **window)

    def evaluation_windows(self, segments, batch_size=8):
        """Yield raw observation histories and real future targets, without training transforms or tail padding."""
        past = self.n_obs_steps - 1
        for packed, segment in enumerate(np.flatnonzero(self.episode_mask).tolist()):
            if segment not in segments:
                continue
            first, stop = self.window_offsets[packed:packed + 2]
            for start in range(first, stop, batch_size):
                batch, local, _ = self.read_windows(np.arange(start, min(start + batch_size, stop)))
                targets = batch.pop(self.action_key)
                for i, row in enumerate(local[:, past].tolist()):
                    obs = {key: values[i] for key, values in batch.items()}
                    yield segment, row, obs, targets[i, past:past + self.lengths[packed] - row]

    def window_batch(self, indices, epoch_key):
        batch, _, valid = self.read_windows(indices)
        actions = torch.from_numpy(batch.pop(self.action_key))
        seeds = None
        if self.augment:
            # Tie augmentation to the window, independent of batching and worker assignment.
            seeds = [None] * len(indices) if epoch_key is None else (indices.astype(np.uint64) ^ epoch_key).tolist()
            if self.augmentations:
                augment_windows(batch, self.augmentations, seeds)
        obs = observation_tensors(batch, self.rgb_config, color_aug=self.rgb_color_aug, seeds=seeds)
        result = {"obs": obs, "action": actions}
        if valid is not None:
            result["action_valid"] = torch.from_numpy(valid)
        return result
