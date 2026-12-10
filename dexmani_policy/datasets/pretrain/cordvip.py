from __future__ import annotations

from copy import copy

import numpy as np
import torch
from torch.utils.data import Dataset

from dexmani_policy.datasets.episode_store import EpisodeStore
from dexmani_policy.datasets.sampler import SequenceSampler
from dexmani_policy.datasets.split import format_split_summary, split_episodes


class CordViPPretrainDataset(Dataset):
    sensor_modalities = ("hand_pointcloud", "object_pointcloud", "joint_state")

    def __init__(self, zarr_path, *, contact_loss_weight, seed=42, val_episodes=0,
                 max_train_episodes=None, obs_horizon=4, pad_before=None, pad_after=0) -> None:
        self.consumed_fields: dict[str, slice | None] = {
            "hand_pointcloud": slice(0, 3), "object_pointcloud": slice(0, 3), "joint_state": None,
        }
        if contact_loss_weight > 0:
            self.consumed_fields["contact_map"] = None
        store = self.episode_store = EpisodeStore(zarr_path, keys=self.consumed_fields, pc_dim=3)
        self.obs_horizon = obs_horizon
        self.pad_before = obs_horizon - 1 if pad_before is None else pad_before
        self.pad_after = pad_after
        if contact_loss_weight > 0:
            contact_map = store["contact_map"]
            if contact_map.shape != store["object_pointcloud"].shape[:2]:
                raise ValueError("Contact labels must match the object point slots in every frame")
            if contact_map.dtype.kind != "f":
                raise ValueError(f"{store.path}: contact_map must be floating point")
        self.train_mask, self.val_mask = split_episodes(
            store.episode_groups, seed=seed, val_episodes=val_episodes, max_train_episodes=max_train_episodes,
        )
        self.sampler = self.build_sampler(self.train_mask)
        if not len(self.sampler):
            raise ValueError("No CordViP training windows")

    def build_sampler(self, mask: np.ndarray) -> SequenceSampler:
        return SequenceSampler(
            self.episode_store, self.obs_horizon, self.pad_before, self.pad_after,
            episode_mask=mask,
            fields=self.consumed_fields,
        )

    def __len__(self) -> int:
        return len(self.sampler)

    def __getitem__(self, index: int):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]):
        batch = []
        samples, field_rows = self.sampler.sample_batch(indices)
        for index, sample in enumerate(samples):
            obs = {key: torch.as_tensor(sample[key]) for key in self.sensor_modalities}
            rows = field_rows["joint_state"][index]
            item: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {
                "obs": obs, "joint_history_mask": torch.from_numpy(rows < rows[-1]),
            }
            if "contact_map" in sample:
                item["contact_map"] = torch.as_tensor(sample["contact_map"])
            batch.append(item)
        return batch

    def training_summary(self) -> str:
        store = self.episode_store
        return (
            f"{store.path}: {format_split_summary(store, self.train_mask, self.val_mask)}; "
            f"train windows={len(self):,}"
        )

    def iter_normalization_data(self, key: str):
        return self.episode_store.iter_validated_chunks(
            key, columns=self.consumed_fields[key], episode_mask=self.train_mask,
        )

    def get_validation_dataset(self) -> CordViPPretrainDataset | None:
        if not self.val_mask.any():
            return None
        result = copy(self)
        result.sampler = self.build_sampler(self.val_mask)
        if not len(result):
            raise ValueError("No CordViP validation windows in selected val episodes")
        return result
