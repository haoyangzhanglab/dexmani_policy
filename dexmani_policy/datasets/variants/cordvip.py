"""CordViP pretraining sequences for cross-limb prediction and optional contact supervision."""

from typing import Any

import torch
from torch import Tensor
from typing_extensions import NotRequired, TypedDict

from dexmani_policy.common.observations import CORDVIP_FIELDS
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.sequence import BatchIndex, SequenceDataset


class CordViPBatch(TypedDict):
    """Joint-history supervision with optional per-point contact labels."""

    obs: dict[str, Tensor]
    joint_history_mask: Tensor
    contact_map: NotRequired[Tensor]


class CordViPDataset(SequenceDataset[CordViPBatch]):
    """Read past joint states with optional object contact labels."""

    sensor_modalities = CORDVIP_FIELDS

    def __init__(self, cfg: dict[str, Any]) -> None:
        use_contact_labels = cfg["model"]["contact_loss_weight"] > 0
        keys = self.sensor_modalities + (("contact_map",) if use_contact_labels else ())
        store = EpisodeStore(cfg["zarr_path"], keys=keys)

        if use_contact_labels:
            labels = store.data["contact_map"]
            if labels.dtype.kind != "f" or labels.shape[1] != store.frame_shapes["object_pointcloud"][0]:
                raise ValueError("Contact supervision needs one floating-point score per object point")

        super().__init__(store, cfg)

    def __getitem__(self, index: BatchIndex) -> CordViPBatch:
        indices, _ = index
        batch, packed_rows, _ = self.read_sequences(indices)
        obs = {key: torch.from_numpy(batch[key]) for key in self.sensor_modalities}

        # Padding at reset can repeat the current target in earlier history slots.
        past = packed_rows < packed_rows[:, -1:]
        result: CordViPBatch = {"obs": obs, "joint_history_mask": torch.from_numpy(past)}
        if "contact_map" in batch:
            result["contact_map"] = torch.from_numpy(batch["contact_map"])
        return result
