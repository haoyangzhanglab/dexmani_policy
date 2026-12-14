import logging
from collections.abc import Callable, Sequence
from math import prod
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

from dexmani_policy.common.camera import preprocess_rgb
from dexmani_policy.common.observations import FIXED_OBSERVATION_SHAPES
from dexmani_policy.datasets.episode_store import EpisodeStore
from dexmani_policy.datasets.transforms import build_augmentors
from dexmani_policy.datasets.windows import EpisodeWindows


class DemonstrationDataset(EpisodeWindows):
    def __init__(
        self, zarr_path: str | Path, *, sensor_modalities: list[str],
        horizon: int, obs_horizon: int, n_action_steps: int,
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
        # Structured observations retain every coordinate. Point clouds share statistics across points.
        self.normalization_dims = {
            key: prod(shape) if key in FIXED_OBSERVATION_SHAPES else shape[-1]
            for key, shape in store.frame_shapes.items()
        }
        self.normalization_dims["action"] = self.normalization_dims.pop(action_key)
        self.augmentors = build_augmentors(augmentation_cfg or {}, store.frame_shapes)
        self.has_random_augmentation = bool(self.augmentors) or (
            "rgb" in sensor_modalities and (rgb_random_crop_size is not None or rgb_color_aug is not None)
        )

        super().__init__(
            store, horizon, obs_horizon=obs_horizon, stream_fields=stream_fields,
            seed=seed, val_episodes=val_episodes, max_train_episodes=max_train_episodes,
            action_key=action_key, n_action_steps=n_action_steps, mask_action_padding=mask_action_padding,
        )

    def width(self, key, expected=None):
        width = self.normalization_dims[key]
        if expected is not None and expected != width:
            raise ValueError(f"Configured dimension {expected} does not match dataset {key} width {width}")
        return width

    def check_pretraining_sources(self, name, task_name, sources):
        """Count both fitting and model selection against the policy's training budget."""
        task = self.episode_store.attrs["task_name"]
        logger = logging.getLogger(__name__)
        if task_name != task:
            logger.warning("Using %s from %s for policy task %s", name, task_name, task)
            return
        held_out = sources.intersection(self.sources["val_episode_ids"])
        if held_out:
            raise ValueError(f"{name} used {len(held_out)} held-out policy sources")
        extra = sources.difference(self.sources["train_episode_ids"])
        if extra:
            logger.warning("%s used %d sources outside the policy training split", name, len(extra))

    def get_batch(self, indices):
        if isinstance(indices, tuple) and not np.isscalar(indices[0]):
            indices, seeds = indices
        else:
            seeds = [None] * len(indices)
        batch, valid, _ = self.read(indices)
        actions = torch.from_numpy(batch.pop(self.action_key))
        # Advanced indexing makes each window writable, even when two windows overlap.
        if self.augmentors:
            # Reuse the generator, but keep each window's independent augmentation stream.
            rng: ModuleType | np.random.RandomState
            rng = np.random if seeds[0] is None else np.random.RandomState(0)
            for i, seed in enumerate(seeds):
                if seed is not None:
                    rng.seed([seed & 0xFFFFFFFF, seed >> 32])
                for modality, prob, transform in self.augmentors:
                    if rng.random() < prob:
                        transform(batch[modality][i], rng)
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
