from __future__ import annotations

from copy import copy

import torch

from dexmani_policy.common.validation import positive_int
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.windows import EpisodeWindowDataset


class CordViPPretrainDataset(EpisodeWindowDataset):
    sensor_modalities = ("hand_pointcloud", "object_pointcloud", "joint_state")
    has_random_augmentation = False

    def __init__(self, zarr_path, *, contact_loss_weight, n_obs_steps, seed=42, val_episodes=0,
                 max_train_episodes=None, stream_fields=()) -> None:
        keys = self.sensor_modalities + (("contact_map",) if contact_loss_weight > 0 else ())
        store = EpisodeStore(zarr_path, keys=keys, pc_dim=3)
        n_obs_steps = positive_int(n_obs_steps, "n_obs_steps")
        if contact_loss_weight > 0:
            contact_map = store["contact_map"]
            if contact_map.shape != store["object_pointcloud"].shape[:2]:
                raise ValueError("Contact labels must match the object point slots in every frame")
            if contact_map.dtype.kind != "f":
                raise ValueError(f"{store.path}: contact_map must be floating point")
        super().__init__(
            store, n_obs_steps, n_obs_steps=n_obs_steps, stream_fields=stream_fields,
            seed=seed, val_episodes=val_episodes, max_train_episodes=max_train_episodes,
        )

    def get_batch(self, indices):
        batch, _, local = self.read_windows(indices)
        obs = {key: torch.from_numpy(batch[key]) for key in self.sensor_modalities}
        result = {"obs": obs, "joint_history_mask": torch.from_numpy(local < local[:, -1:])}
        if "contact_map" in batch:
            result["contact_map"] = torch.from_numpy(batch["contact_map"])
        return result

    def get_validation_dataset(self) -> CordViPPretrainDataset | None:
        if not self.val_mask.any():
            return None
        result = copy(self)
        result.select_episodes(self.val_mask)
        return result
