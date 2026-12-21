"""Policy observations and aligned action chunks from demonstration windows."""

import numpy as np
import torch

from dexmani_policy.common.observations import observation_tensors
from dexmani_policy.datasets.augmentation import augment_windows, build_augmentations, build_rgb_augmentation
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.windows import EpisodeWindowDataset


class DemonstrationDataset(EpisodeWindowDataset):
    def __init__(self, cfg, *, mask_action_padding, evaluation_path=None):
        data = cfg["dataset"]
        encoder = cfg["policy"]["encoder"]
        action_key = cfg["action_key"]
        self.sensor_modalities = data["sensor_modalities"]
        self.rgb_config = encoder.get("rgb")
        store = EpisodeStore(
            cfg["zarr_path"] if evaluation_path is None else evaluation_path,
            keys=(*self.sensor_modalities, action_key), pc_dim=encoder.get("pc_dim"),
            point_cloud_key=data.get("point_cloud_key", "point_cloud"),
        )
        action_space = "eef_rotvec" if action_key == "action_rotvec" else "joint"
        if store.attrs["action_space"] != action_space:
            raise ValueError(f"Dataset action_space must be {action_space} for {action_key}")
        # DexManiSim omits this attribute. DexJoCo records it explicitly.
        timing = store.attrs.get("observation_timing", "before_action" if action_space == "joint" else None)
        if timing != "before_action":
            raise ValueError(f"Expected observation_timing='before_action', got {timing!r}")

        evaluation = evaluation_path is not None
        super().__init__(store, cfg, mask_action_padding=mask_action_padding, evaluation=evaluation)
        transforms = {} if evaluation else data
        color = transforms.get("rgb_color_aug")
        self.rgb_color_aug = build_rgb_augmentation(**color) if color else None
        self.augmentations = build_augmentations(store.frame_shapes, **(transforms.get("augmentation_cfg") or {}))

    def check_sources(self, task_name, fit_ids, *, selection_ids=(), episodes=()):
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
        if epoch_key is not None and (self.augmentations or self.rgb_color_aug is not None):
            # Tie augmentation to the window, independent of batching and worker assignment.
            seeds = (indices.astype(np.uint64) ^ epoch_key).tolist()
            if self.augmentations:
                augment_windows(batch, self.augmentations, seeds)
        obs = observation_tensors(batch, self.rgb_config, color_aug=self.rgb_color_aug, seeds=seeds)
        result = {"obs": obs, "action": actions}
        if valid is not None:
            result["action_valid"] = torch.from_numpy(valid)
        return result


class CordViPPretrainDataset(EpisodeWindowDataset):
    sensor_modalities = ("hand_pointcloud", "object_pointcloud", "joint_state")

    def __init__(self, cfg):
        contact = cfg["model"]["contact_loss_weight"] > 0
        keys = self.sensor_modalities + (("contact_map",) if contact else ())
        store = EpisodeStore(cfg["zarr_path"], keys=keys, pc_dim=3)
        if "contact_map" in store.data:
            labels = store.data["contact_map"]
            if labels.dtype.kind != "f" or labels.shape != store.data["object_pointcloud"].shape[:2]:
                raise ValueError("Contact supervision needs one floating-point score per object point")
        super().__init__(store, cfg)

    def window_batch(self, indices, _):
        batch, local, _ = self.read_windows(indices)
        obs = {key: torch.from_numpy(batch[key]) for key in self.sensor_modalities}
        result = {"obs": obs, "joint_history_mask": torch.from_numpy(local < local[:, -1:])}
        if "contact_map" in batch:
            result["contact_map"] = torch.from_numpy(batch["contact_map"])
        return result
