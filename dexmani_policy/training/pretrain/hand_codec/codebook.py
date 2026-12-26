"""Export PC1-ordered hand poses and load them into a DQ-RISE policy."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from dexmani_policy.common.io import atomic_path
from dexmani_policy.common.normalizer import FieldNormalizer
from dexmani_policy.training.initialization import initialize_policy

if TYPE_CHECKING:
    from dexmani_policy.datasets.demo import DemoDataset

LEARNED_RVQ_WEIGHTS = {"equal_weight_pc1_radians": False, "xhand_learned_rvq_pc1": True}


def export_codebook(output: Path, poses: torch.Tensor, epoch: int, checkpoint: dict[str, Any]) -> None:
    export = checkpoint["codebook_export"]
    learned = LEARNED_RVQ_WEIGHTS[export]
    state = checkpoint["normalizer_state"]
    scale, offset = state["scale"], state["offset"]
    table = dict(
        hand_prototypes=poses,
        hand_normalizer_scale=torch.ones_like(scale) if learned else scale,
        hand_normalizer_offset=torch.zeros_like(offset) if learned else offset,
        codebook_export=export,
        task_name=checkpoint["task_name"],
        epoch=epoch,
        **checkpoint["training_data"],
    )
    with atomic_path(output) as temporary, temporary.open("wb") as file:
        np.savez(file, **table)


def initialize_dqrise(cfg: dict[str, Any], dataset: DemoDataset) -> torch.nn.Module:
    """Fit arm coordinates on demonstrations and keep the exported hand coordinates."""
    if cfg["normalization"]["action"] != "limits":
        raise ValueError("DQ-RISE requires the codebook's limits normalization")
    with np.load(Path(cfg["initialization"]["codebook"]).expanduser()) as data:
        if cfg["action_key"] == "action_rotvec" and data["train_group"].item() != cfg["train_group"]:
            raise ValueError("Codebook and policy use different DexJoCo randomization groups")
        dataset.check_sources(
            data["task_name"].item(),
            data["train_episode_ids"].tolist(),
            selection_ids=data["selection_ids"].tolist(),
            episodes=data.get("episodes", ()),
        )
        cfg["codebook_export"] = data["codebook_export"].item()
        poses = torch.from_numpy(data["hand_prototypes"])
        hand = FieldNormalizer(
            torch.from_numpy(data["hand_normalizer_scale"]), torch.from_numpy(data["hand_normalizer_offset"])
        )
    if not len(poses) or not torch.isfinite(poses).all():
        raise ValueError("Hand prototypes must be nonempty and finite")
    hand.validate("hand")
    hand.check_width(poses)
    cfg["policy"]["num_codes"] = len(poses)
    model = initialize_policy(cfg, dataset)
    model.hand_codebook.load_state_dict({"hand_prototypes": poses})
    # Keep the arm in the policy's reference frame and the hand in the codebook's coordinates.
    action = model.normalizer["action"]
    action.scale[model.arm_dim :].copy_(hand.scale)
    action.offset[model.arm_dim :].copy_(hand.offset)
    return model
