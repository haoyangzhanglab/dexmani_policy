from __future__ import annotations

from copy import copy

import numpy as np
import torch
from torch.utils.data import Dataset

from dexmani_policy.common.config import positive_int
from dexmani_policy.datasets.episode_store import EpisodeStore
from dexmani_policy.datasets.sampler import SequenceSampler
from dexmani_policy.datasets.split import split_episodes


class CordViPPretrainDataset(Dataset):
    sensor_modalities = ("hand_pointcloud", "object_pointcloud", "joint_state")
    has_random_augmentation = False

    def __init__(self, zarr_path, *, contact_loss_weight, obs_horizon, seed=42, val_episodes=0,
                 max_train_episodes=None) -> None:
        keys = self.sensor_modalities + (("contact_map",) if contact_loss_weight > 0 else ())
        store = self.episode_store = EpisodeStore(zarr_path, keys=keys, pc_dim=3)
        self.obs_horizon = positive_int(obs_horizon, "obs_horizon")
        if contact_loss_weight > 0:
            contact_map = store["contact_map"]
            if contact_map.shape != store["object_pointcloud"].shape[:2]:
                raise ValueError("Contact labels must match the object point slots in every frame")
            if contact_map.dtype.kind != "f":
                raise ValueError(f"{store.path}: contact_map must be floating point")
        self.train_mask, self.val_mask = split_episodes(
            store.episode_ids, seed=seed, val_episodes=val_episodes, max_train_episodes=max_train_episodes,
        )
        self.sampler = self.build_sampler(self.train_mask)

    def build_sampler(self, mask: np.ndarray) -> SequenceSampler:
        return SequenceSampler(
            self.episode_store, self.obs_horizon, obs_horizon=self.obs_horizon, episode_mask=mask,
        )

    def __len__(self) -> int:
        return len(self.sampler)

    def __getitem__(self, index: int):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]):
        batch, _, rows = self.sampler.sample_batch(indices)
        history = torch.from_numpy(rows < rows[:, -1:])
        samples = []
        for i, mask in enumerate(history):
            obs = {key: torch.from_numpy(batch[key][i]) for key in self.sensor_modalities}
            item = {"obs": obs, "joint_history_mask": mask}
            if "contact_map" in batch:
                item["contact_map"] = torch.from_numpy(batch["contact_map"][i])
            samples.append(item)
        return samples

    def get_validation_dataset(self) -> CordViPPretrainDataset | None:
        if not self.val_mask.any():
            return None
        result = copy(self)
        result.sampler = self.build_sampler(self.val_mask)
        return result
