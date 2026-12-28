"""DQ-RISE jointly generates the arm trajectory and a continuous hand-pose rank."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from dexmani_policy.common.actions import arm_hand_dims
from dexmani_policy.common.normalizer import FieldNormalizer
from dexmani_policy.models.action.backbones.ditx import DiTX
from dexmani_policy.models.action.denoising.flow import RectifiedFlow
from dexmani_policy.models.action.representations.hand_codebook import HandStateCodebook
from dexmani_policy.models.obs.point_tokens import PointTokenizer
from dexmani_policy.policies.base import DenoisingPolicy
from dexmani_policy.training.initialization import initialize_policy

if TYPE_CHECKING:
    from dexmani_policy.datasets.demo import DemoDataset


class DQRISEPolicy(DenoisingPolicy):
    """Replace the hand joints with a scalar codebook rank while preserving the arm trajectory."""

    supported_action_keys = ("action", "action_rotvec")

    def __init__(
        self,
        horizon: int,
        n_obs_steps: int,
        action_dim: int,
        encoder: dict[str, Any],
        backbone: dict[str, Any],
        decoder: dict[str, Any],
        num_codes: int,
        center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        self.arm_dim, self.hand_dim = arm_hand_dims(action_dim)
        self.obs_encoder = PointTokenizer(n_obs_steps=n_obs_steps, **encoder)

        # The hand rank occupies one channel after the physical arm trajectory.
        backbone = backbone.copy()
        factorized = backbone.pop("factorized")
        model = DiTX(
            horizon=horizon,
            action_dim=self.arm_dim + 1,
            n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim,
            arm_dim=self.arm_dim if factorized else None,
            **backbone,
        )
        self.action_decoder = RectifiedFlow(model, **decoder)
        self.hand_codebook = HandStateCodebook(self.hand_dim, num_codes)

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Find the nearest hand prototype in codebook coordinates and retain the arm channels."""
        arm, hand = super().encode_actions(actions).split((self.arm_dim, self.hand_dim), dim=-1)
        return torch.cat((arm, self.hand_codebook.encode(hand)), dim=-1)

    def decode_actions(self, prediction: torch.Tensor) -> torch.Tensor:
        arm = prediction[..., :-1]
        hand = self.hand_codebook.decode(prediction[..., -1])
        return super().decode_actions(torch.cat((arm, hand), dim=-1))


def initialize_dqrise(cfg: dict[str, Any], dataset: DemoDataset) -> torch.nn.Module:
    """Fit arm coordinates on demonstrations and keep the exported hand coordinates."""
    with np.load(Path(cfg["initialization"]["codebook"]).expanduser()) as data:
        if cfg["action_key"] == "action_rotvec" and data["train_group"].item() != cfg["train_group"]:
            raise ValueError("Codebook and policy use different DexJoCo randomization groups")
        dataset.check_sources(data["task_name"].item(), data["episodes"].tolist())
        cfg["codebook_export"] = data["codebook_export"].item()
        cfg["pretraining"] = json.loads(data["pretraining"].item())
        if "selection_ids" in data:
            cfg["pretraining"]["selection_ids"] = sorted(data["selection_ids"].tolist())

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
