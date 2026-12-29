"""Policy observations and aligned action chunks from demonstration windows."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from dexmani_policy.common.observations import PolicyBatch, observation_tensors, uses_adaptive_pc_dim
from dexmani_policy.datasets.augmentation import augment_windows, build_augmentations, build_rgb_augmentation
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.sequence import BatchIndex, SequenceDataset


class DemoDataset(SequenceDataset[PolicyBatch]):
    """Assemble policy windows or action-only windows for temporal VAE training."""

    action_key: str
    uses_control_dt = True

    def __init__(self, cfg: dict[str, Any], *, mask_action_padding: bool = False) -> None:
        data = cfg["dataset"]
        policy = cfg["policy"]
        encoder = policy.get("encoder", {})

        self.action_key = cfg["action_key"]
        self.sensor_modalities = data["sensor_modalities"]
        self.rgb_config = encoder.get("rgb")

        # For DP3, pc_dim=3 selects XYZ even from XYZRGB demonstrations.
        pc_dim = encoder.get("pc_dim")
        xyz_only = pc_dim == 3 and not uses_adaptive_pc_dim(policy)
        store = EpisodeStore(
            cfg["zarr_path"],
            keys=(*self.sensor_modalities, self.action_key),
            point_cloud_key=data.get("point_cloud_key"),
            pc_dim=None if xyz_only else pc_dim,
            xyz_only=xyz_only,
        )

        action_space = "eef_rotvec" if self.action_key == "action_rotvec" else "joint"
        if store.attrs["action_space"] != action_space:
            raise ValueError(f"Dataset action_space must be {action_space} for {self.action_key}")

        # DexManiSim pairs frames before each action without a timing attribute.
        default_timing = "before_action" if action_space == "joint" and not store.is_real else None
        if store.attrs.get("observation_timing", default_timing) != "before_action":
            raise ValueError("Demonstrations must record observations before each action")

        super().__init__(store, cfg, mask_action_padding=mask_action_padding)

        rgb_aug_cfg = data.get("rgb_color_aug")
        self.rgb_color_aug = build_rgb_augmentation(**rgb_aug_cfg) if rgb_aug_cfg else None
        self.augmentations = build_augmentations(store.frame_shapes, **(data.get("augmentation_cfg") or {}))

    def check_sources(self, task_name: str, episodes: Sequence[Sequence[str | int]]) -> None:
        """Compare simulator episode IDs or the exact Raw segments used for real demonstrations."""
        store = self.episode_store
        store.validate_task(task_name)
        if not store.is_real:
            if {row[0] for row in episodes} != set(self.train_ids):
                raise ValueError("Pretraining and policy must use the same demonstrations")
            return

        # A NumPy codebook stores UUIDs and row indices together as strings.
        spans = sorted([uid, int(start), int(stop)] for uid, start, stop in episodes)
        if spans != sorted(store.episode_ranges(self.episode_mask)):
            raise ValueError("Pretraining and policy must use the same Raw rows")

    def __getitem__(self, index: BatchIndex) -> PolicyBatch:
        indices, epoch_key = index
        batch, _, action_valid = self.read_sequences(indices)
        actions = torch.from_numpy(batch.pop(self.action_key))

        # Tie augmentation to the window, independent of batching and worker assignment.
        window_seeds = (
            (indices.astype(np.uint64) ^ epoch_key).tolist() if self.augmentations or self.rgb_color_aug else ()
        )
        if self.augmentations:
            augment_windows(batch, self.augmentations, window_seeds)

        obs = observation_tensors(batch, self.rgb_config, color_aug=self.rgb_color_aug, seeds=window_seeds)

        result: PolicyBatch = {"obs": obs, "action": actions}
        if action_valid is not None:
            result["action_valid"] = torch.from_numpy(action_valid)
        return result
