from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from dexmani_policy.common.image_util import preprocess_rgb
from dexmani_policy.datasets.episode_store import EpisodeStore
from dexmani_policy.datasets.sampler import SequenceSampler
from dexmani_policy.datasets.split import split_episodes
from dexmani_policy.datasets.transforms import build_augmentors


class DemonstrationDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        zarr_path: str | Path,
        *,
        sensor_modalities: list[str],
        horizon: int,
        obs_horizon: int,
        n_action_steps: int,
        action_key: str,
        seed: int = 42,
        val_episodes: int = 0,
        max_train_episodes: int | None = None,
        augmentation_cfg: dict | None = None,
        rgb_preprocess_size: Sequence[int] | None = None,
        rgb_random_crop_size: Sequence[int] | None = None,
        rgb_color_aug: Callable[[torch.Tensor], torch.Tensor] | None = None,
        pc_dim: int | None = None,
        point_cloud_key: str = "point_cloud",
    ) -> None:
        self.action_key = action_key
        self.rgb_preprocess_size = rgb_preprocess_size
        self.rgb_random_crop_size = rgb_random_crop_size
        self.rgb_color_aug = rgb_color_aug
        self.random_rgb = "rgb" in sensor_modalities and (
            rgb_random_crop_size is not None or self.rgb_color_aug is not None
        )

        self.sensor_modalities = sensor_modalities
        store = self.episode_store = EpisodeStore(
            zarr_path, keys=(*sensor_modalities, action_key), pc_dim=pc_dim, point_cloud_key=point_cloud_key,
        )
        self.augmentors = build_augmentors(augmentation_cfg or {}, store.frame_shapes)
        self.has_random_augmentation = bool(self.augmentors) or self.random_rgb

        self.train_mask, self.val_mask = split_episodes(
            store.episode_ids, val_episodes=val_episodes,
            seed=seed, max_train_episodes=max_train_episodes,
        )
        if len(store[action_key].shape) != 2:
            raise ValueError("Stored actions must have shape [T,D]")
        self.sampler = SequenceSampler(
            store, horizon, episode_mask=self.train_mask, obs_horizon=obs_horizon,
            action_key=action_key, n_action_steps=n_action_steps,
        )
        if not len(self.sampler):
            raise ValueError("No training sequence windows: selected episodes are too short")

    def __len__(self):
        return len(self.sampler)

    def __getitem__(self, idx):
        return self.__getitems__([idx])[0]

    def __getitems__(self, indices):
        seeded = len(indices) > 0 and isinstance(indices[0], tuple)
        if seeded:
            indices, seeds = zip(*indices)
        else:
            seeds = [None] * len(indices)
        batch, valid, _ = self.sampler.sample_batch(indices)
        # Advanced indexing makes each window writable, even when two windows overlap.
        if self.augmentors:
            for i, seed in enumerate(seeds):
                rng = np.random if seed is None else np.random.RandomState([seed & 0xFFFFFFFF, seed >> 32])
                for modality, prob, transform in self.augmentors:
                    if rng.random() < prob:
                        transform(batch[modality][i], rng)
        samples = [
            {
                "obs": {key: torch.from_numpy(batch[key][i]) for key in self.sensor_modalities},
                "action": torch.from_numpy(batch[self.action_key][i]),
                "action_valid": torch.from_numpy(valid[i]),
            }
            for i in range(len(indices))
        ]
        if "rgb" not in batch:
            return samples

        seed_rgb = seeded and self.random_rgb
        # Seed each RGB window independently, restoring the CPU RNG once per batch.
        with torch.random.fork_rng(devices=[], enabled=seed_rgb):
            for sample, seed in zip(samples, seeds):
                if seed_rgb:
                    torch.default_generator.manual_seed(seed)
                preprocess_rgb(
                    sample["obs"], resize_hw=self.rgb_preprocess_size, crop_hw=self.rgb_random_crop_size,
                    training=True, color_augmentation=self.rgb_color_aug,
                )
        return samples
