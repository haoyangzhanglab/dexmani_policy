"""Policy observations and aligned action chunks from demonstration windows."""

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import torch

from dexmani_policy.common.observations import CORDVIP_FIELDS, CordViPBatch, PolicyBatch, observation_tensors
from dexmani_policy.datasets.augmentation import augment_windows, build_augmentations, build_rgb_augmentation
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.windows import EpisodeWindowDataset, WindowIndex


class DemonstrationDataset(EpisodeWindowDataset[PolicyBatch]):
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

    def __getitem__(self, index: WindowIndex) -> PolicyBatch:
        indices, epoch_key = index
        batch, _, valid = self.read_windows(indices)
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


class CordViPPretrainDataset(EpisodeWindowDataset[CordViPBatch]):
    """Read past joint states with optional object contact labels."""

    sensor_modalities = CORDVIP_FIELDS

    def __init__(self, zarr_path: str, data: dict[str, Any], *, min_frames: int, contact: bool) -> None:
        keys = self.sensor_modalities + (("contact_map",) if contact else ())
        store = EpisodeStore(zarr_path, keys=keys, pc_dim=3)
        if contact:
            labels = store.data["contact_map"]
            if labels.dtype.kind != "f" or labels.shape != store.data["object_pointcloud"].shape[:2]:
                raise ValueError("Contact supervision needs one floating-point score per object point")
        # Match eligible policy episodes, but supervise every frame with the pretraining history.
        history = data["history_steps"]
        super().__init__(store, data, horizon=history, n_obs_steps=history, min_frames=min_frames)

    def __getitem__(self, index: WindowIndex) -> CordViPBatch:
        indices, _ = index
        batch, local, _ = self.read_windows(indices)
        obs = {key: torch.from_numpy(batch[key]) for key in self.sensor_modalities}
        result: CordViPBatch = {"obs": obs, "joint_history_mask": torch.from_numpy(local < local[:, -1:])}
        if "contact_map" in batch:
            result["contact_map"] = torch.from_numpy(batch["contact_map"])
        return result
