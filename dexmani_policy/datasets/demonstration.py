from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from dexmani_policy.common.config import (
    CALIBRATED_POINT_CLOUD_FIELDS,
    POINT_CLOUD_FIELDS,
)
from dexmani_policy.common.image_util import preprocess_rgb
from dexmani_policy.common.pytorch_util import dict_apply
from dexmani_policy.datasets.episode_store import EpisodeStore
from dexmani_policy.datasets.sampler import SequenceSampler
from dexmani_policy.datasets.split import format_split_summary, split_episodes
from dexmani_policy.datasets.transforms import (
    AUGMENTATION_SPECS,
    Augmentation,
    PointColorJitter,
    PointCoordinateNoise,
)


@contextmanager
def _augmentation_rng(seed):
    if seed is None:
        yield
        return
    numpy_state = np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        try:
            np.random.seed([seed & 0xFFFFFFFF, seed >> 32])
            torch.default_generator.manual_seed(seed)
            yield
        finally:
            np.random.set_state(numpy_state)


class DemonstrationDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        zarr_path: str | Path,
        *,
        sensor_modalities: list[str],
        obs_horizon: int,
        seed: int = 42,
        horizon: int = 1,
        pad_before: int = 0,
        pad_after: int = 0,
        val_episodes: int = 0,
        max_train_episodes: int | None = None,
        augmentation_cfg: dict | None = None,
        action_key: str = "action",
        rgb_preprocess_size: Sequence[int] | None = None,
        rgb_random_crop_size: Sequence[int] | None = None,
        rgb_color_aug: Callable[[torch.Tensor], torch.Tensor] | None = None,
        pc_dim: int | None = None,
    ) -> None:
        super().__init__()

        self.action_key = action_key
        if pc_dim is not None and (type(pc_dim) is not int or pc_dim not in (3, 6)):
            raise ValueError("pc_dim must be 3 (XYZ), 6 (XYZRGB), or None (all stored channels)")
        self.pc_dim = pc_dim
        self.obs_horizon = obs_horizon
        if not 1 <= self.obs_horizon <= horizon:
            raise ValueError("obs_horizon must satisfy 1 <= N <= horizon")
        self.rgb_preprocess_size = rgb_preprocess_size
        self.rgb_random_crop_size = rgb_random_crop_size
        self.rgb_color_aug = rgb_color_aug
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after

        self.sensor_modalities = sensor_modalities
        self.consumed_fields = self._build_fields()
        self.episode_store = EpisodeStore(zarr_path, keys=self.consumed_fields, pc_dim=pc_dim)
        self.build_augmentors(augmentation_cfg)

        self.train_mask, self.val_mask = split_episodes(
            self.episode_store.episode_groups, val_episodes=val_episodes,
            seed=seed, max_train_episodes=max_train_episodes,
        )
        if len(self.episode_store[action_key].shape) != 2:
            raise ValueError("Stored actions must have shape [T,D]")
        self.sampler = self.build_sampler(self.train_mask)
        if not len(self.sampler):
            raise ValueError("No training sequence windows: selected episodes are too short")

    @property
    def has_random_augmentation(self):
        return bool(self.augmentors) or (
            "rgb" in self.sensor_modalities
            and (self.rgb_random_crop_size is not None or self.rgb_color_aug is not None)
        )

    def _build_fields(self) -> dict[str, slice | None]:
        return {
            key: slice(0, self.pc_dim) if self.pc_dim is not None and key in POINT_CLOUD_FIELDS else None
            for key in (*self.sensor_modalities, self.action_key)
        }

    @property
    def action_dim(self):
        return self.episode_store[self.action_key].shape[-1]

    @property
    def action_start_index(self):
        return self.obs_horizon - 1

    def training_summary(self):
        store = self.episode_store
        validation_note = "val 留出但未验证; " if self.val_mask.any() else ""
        return (
            f"{Path(store.path).name}: {format_split_summary(store, self.train_mask, self.val_mask)}; "
            f"{validation_note}train windows={len(self):,}; "
            f"fields={', '.join(self.consumed_fields)}"
        )

    def build_sampler(self, episode_mask):
        return SequenceSampler(
            self.episode_store, self.horizon, self.pad_before, self.pad_after, episode_mask=episode_mask,
            fields=self.consumed_fields, field_horizons={key: self.obs_horizon for key in self.sensor_modalities},
        )

    def __len__(self):
        return len(self.sampler)

    def sample_to_data(self, sample):
        return {
            "obs": {key: sample[key] for key in self.sensor_modalities},
            "action": sample[self.action_key],
        }

    def __getitem__(self, idx):
        return self.__getitems__([idx])[0]

    def __getitems__(self, indices):
        keys = [index if isinstance(index, tuple) else (index, None) for index in indices]
        samples = self._read_samples([index for index, _ in keys])
        return [self._prepare_sample(sample, seed) for sample, (_, seed) in zip(samples, keys)]

    def _read_samples(self, indices):
        return self.sampler.sample_batch(indices)

    def _prepare_sample(self, sample, seed=None):
        data = self.sample_to_data(sample)
        obs = data["obs"]
        # Each sample has a separate writable row range for in-place augmentation.
        with _augmentation_rng(seed):
            for modality, augmentor in self.augmentors:
                if np.random.random() < augmentor.prob:
                    augmentor.augment(obs[modality])
            data = dict_apply(data, torch.as_tensor)
            if "rgb" in data["obs"]:
                preprocess_rgb(
                    data["obs"], resize_hw=self.rgb_preprocess_size, crop_hw=self.rgb_random_crop_size,
                    training=True, color_augmentation=self.rgb_color_aug,
                )
        return data

    def build_augmentors(self, augmentation_cfg) -> None:
        self.augmentors: list[tuple[str, Augmentation]] = []
        calibrated = CALIBRATED_POINT_CLOUD_FIELDS.issubset(self.sensor_modalities)
        augmentation = augmentation_cfg or {}
        for section, cls, key, modality in AUGMENTATION_SPECS:
            if modality not in self.sensor_modalities:
                continue
            config = (augmentation.get(section) or {}).get(key)
            if not config:
                continue
            augmentor = cls(**config)
            if augmentor.prob == 0:
                continue
            if isinstance(augmentor, PointColorJitter) and (self.pc_dim or self.episode_store[modality].shape[-1]) < 6:
                raise ValueError("Point color augmentation requires XYZRGB channels")
            if calibrated and isinstance(augmentor, PointCoordinateNoise) and augmentor.noise_std > 0:
                raise ValueError("Calibrated RGB/point clouds cannot use independent XYZ coordinate noise")
            self.augmentors.append((modality, augmentor))

    def iter_normalization_data(self, key):
        field = self.action_key if key == "action" else key
        columns = self.consumed_fields[field]
        yield from self.episode_store.iter_validated_chunks(field, columns=columns, episode_mask=self.train_mask)

    def validate_training_data(self):
        self.episode_store.validate_fields(self.consumed_fields, self.train_mask)
