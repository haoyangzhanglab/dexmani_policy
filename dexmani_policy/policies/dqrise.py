"""DQ-RISE jointly generates the arm trajectory and a continuous hand-pose rank."""

from typing import Any

import torch

from dexmani_policy.common.actions import arm_hand_dims
from dexmani_policy.models.action.representations.codebook import HandStateCodebook
from dexmani_policy.models.obs.point_token import PointTokenObsEncoder
from dexmani_policy.policies.base import DenoisingPolicy
from dexmani_policy.policies.components import build_dit_flow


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
        self.obs_encoder = PointTokenObsEncoder(n_obs_steps=n_obs_steps, **encoder)
        self.action_decoder = build_dit_flow(
            backbone,
            decoder,
            horizon=horizon,
            action_dim=self.arm_dim + 1,
            n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim,
            arm_dim=self.arm_dim,
        )
        self.hand_codebook = HandStateCodebook(self.hand_dim, num_codes)

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Find the nearest hand prototype in normalized joint space and retain the arm channels."""
        arm, hand = super().encode_actions(actions).split((self.arm_dim, self.hand_dim), dim=-1)
        return torch.cat((arm, self.hand_codebook.encode(hand)), dim=-1)

    def decode_actions(self, prediction: torch.Tensor) -> torch.Tensor:
        arm = prediction[..., :-1]
        hand = self.hand_codebook.decode(prediction[..., -1])
        return super().decode_actions(torch.cat((arm, hand), dim=-1))
