"""CordViP pretraining sequences for cross-limb prediction and optional contact supervision."""

from typing import Any

import torch

from dexmani_policy.common.observations import CORDVIP_FIELDS, CordViPBatch
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.sequence import BatchIndex, SequenceDataset


class CordViPDataset(SequenceDataset[CordViPBatch]):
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

    def __getitem__(self, index: BatchIndex) -> CordViPBatch:
        indices, _ = index
        batch, local, _ = self.read_sequences(indices)
        obs = {key: torch.from_numpy(batch[key]) for key in self.sensor_modalities}
        result: CordViPBatch = {"obs": obs, "joint_history_mask": torch.from_numpy(local < local[:, -1:])}
        if "contact_map" in batch:
            result["contact_map"] = torch.from_numpy(batch["contact_map"])
        return result
