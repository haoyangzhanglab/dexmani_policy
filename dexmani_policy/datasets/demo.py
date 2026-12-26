"""Policy observations and aligned action chunks from demonstration windows."""

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import torch

from dexmani_policy.common.observations import PolicyBatch, observation_tensors
from dexmani_policy.datasets.augmentation import augment_windows, build_augmentations, build_rgb_augmentation
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.sequence import BatchIndex, SequenceDataset


class DemoDataset(SequenceDataset[PolicyBatch]):
    """Assemble policy windows or action-only windows for temporal VAE training."""

    action_key: str

    def __init__(
        self,
        zarr_path: str,
        data: dict[str, Any],
        *,
        action_key: str,
        horizon: int,
        n_obs_steps: int,
        min_frames: int,
        pc_dim: int | None,
        rgb_config: dict[str, Any] | None,
        mask_action_padding: bool,
    ) -> None:
        self.action_key = action_key
        self.sensor_modalities = data["sensor_modalities"]
        self.rgb_config = rgb_config
        store = EpisodeStore(
            zarr_path,
            keys=(*self.sensor_modalities, action_key),
            pc_dim=pc_dim,
            point_cloud_key=data.get("point_cloud_key"),
        )
        action_space = "eef_rotvec" if self.action_key == "action_rotvec" else "joint"
        if store.attrs["action_space"] != action_space:
            raise ValueError(f"Dataset action_space must be {action_space} for {self.action_key}")
        # Only DexManiSim has implicit pre-action timing. Real and DexJoCo exports declare it.
        dexmani_sim = action_space == "joint" and store.source_ranges is None
        timing = store.attrs.get("observation_timing", "before_action" if dexmani_sim else None)
        if timing != "before_action":
            raise ValueError(f"Expected observation_timing='before_action', got {timing!r}")

        super().__init__(
            store,
            data,
            horizon=horizon,
            n_obs_steps=n_obs_steps,
            min_frames=min_frames,
            mask_action_padding=mask_action_padding,
        )
        color = data.get("rgb_color_aug")
        self.rgb_color_aug = build_rgb_augmentation(**color) if color else None
        self.augmentations = build_augmentations(store.frame_shapes, **(data.get("augmentation_cfg") or {}))

    def check_sources(
        self,
        task_name: str,
        fit_ids: Iterable[str | int],
        *,
        selection_ids: Iterable[str | int] = (),
        episodes: Iterable[Sequence[Any]] = (),
    ) -> None:
        """Simulator seeds identify scenes. Real demonstrations can contain disjoint Raw segments."""
        store = self.episode_store
        store.validate_task(task_name)
        fit, selection = set(fit_ids), set(selection_ids)
        if not fit or fit & selection or (fit | selection) != set(self.train_ids):
            raise ValueError("Pretraining fit and selection must partition the policy demonstrations")
        if store.source_ranges is not None:
            spans = sorted([uid, int(start), int(stop)] for uid, start, stop in episodes)
            if spans != sorted(store.episode_ranges(self.episode_mask)):
                raise ValueError("Pretraining and policy must use the same Raw rows")

    def __getitem__(self, index: BatchIndex) -> PolicyBatch:
        indices, epoch_key = index
        batch, _, valid = self.read_sequences(indices)
        actions = torch.from_numpy(batch.pop(self.action_key))
        # Tie augmentation to the window, independent of batching and worker assignment.
        seeds = (indices.astype(np.uint64) ^ epoch_key).tolist() if self.augmentations or self.rgb_color_aug else ()
        if self.augmentations:
            augment_windows(batch, self.augmentations, seeds)
        obs = observation_tensors(batch, self.rgb_config, color_aug=self.rgb_color_aug, seeds=seeds)
        result: PolicyBatch = {"obs": obs, "action": actions}
        if valid is not None:
            result["action_valid"] = torch.from_numpy(valid)
        return result
