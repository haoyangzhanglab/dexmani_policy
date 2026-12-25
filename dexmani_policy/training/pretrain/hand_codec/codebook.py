"""Export PC1-ordered hand poses and load them into a DQ-RISE policy."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from dexmani_policy.common.io import atomic_path
from dexmani_policy.common.normalizer import FieldNormalizer
from dexmani_policy.models.action.hand_codec.codebook import LEARNED_RVQ_WEIGHTS
from dexmani_policy.training.initialization import initialize_policy, weights_sha256

if TYPE_CHECKING:
    from dexmani_policy.datasets.demonstrations import DemonstrationDataset
    from dexmani_policy.policies.base import BasePolicy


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


def initialize_dqrise(cfg: dict[str, Any], dataset: DemonstrationDataset) -> BasePolicy:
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
        poses = torch.from_numpy(data["hand_prototypes"])
        scale = torch.from_numpy(data["hand_normalizer_scale"])
        offset = torch.from_numpy(data["hand_normalizer_offset"])
    if not len(poses) or not torch.isfinite(poses).all():
        raise ValueError("Hand prototypes must be nonempty and finite")
    hand = FieldNormalizer(scale, offset)
    hand.validate("hand")

    cfg["pretraining_sha256"] = weights_sha256({"poses": poses, "scale": scale, "offset": offset})
    cfg["policy"]["num_codes"] = len(poses)
    model = initialize_policy(cfg, dataset)
    model.hand_codebook.load_state_dict({"hand_prototypes": poses})
    if hand.scale.shape != (model.hand_dim,):
        raise ValueError(f"Hand normalizer requires {model.hand_dim} scales and offsets")
    # Keep the arm in the policy's reference frame and the hand in the codebook's coordinates.
    action = model.normalizer["action"]
    action.scale[model.arm_dim :].copy_(hand.scale)
    action.offset[model.arm_dim :].copy_(hand.offset)
    return model
