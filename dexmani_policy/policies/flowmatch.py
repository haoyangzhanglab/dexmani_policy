"""FlowMatch predicts actions from point tokens conditioned on robot state."""

from typing import Any

import torch

from dexmani_policy.common.actions import arm_hand_dims
from dexmani_policy.models.obs.point_token import PointTokenObsEncoder
from dexmani_policy.policies.base import DenoisingPolicy
from dexmani_policy.policies.components import build_dit_flow


def hand_as_one_mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Match the weight of DQ-RISE's single hand rank while retaining every joint."""
    arm_dim, hand_dim = arm_hand_dims(target.shape[-1])
    arm, hand = (prediction - target).square().split((arm_dim, hand_dim), dim=-1)
    return (arm.sum(dim=-1) + hand.mean(dim=-1)).mean() / (arm_dim + 1)


class FlowMatchPolicy(DenoisingPolicy):
    """Learn a velocity field in continuous action coordinates with a DiT-X backbone."""

    supported_action_keys = ("action", "action_rotvec")
    supports_rtc = True

    def __init__(
        self,
        horizon: int,
        n_obs_steps: int,
        action_dim: int,
        encoder: dict[str, Any],
        backbone: dict[str, Any],
        decoder: dict[str, Any],
        center_rotvec: bool = False,
        hand_loss_as_one: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        if encoder["state_key"] == "joint_state" and action_dim != 19:
            raise ValueError("Joint-state FlowMatch requires the 7+12 joint action layout")

        self.obs_encoder = PointTokenObsEncoder(n_obs_steps=n_obs_steps, **encoder)
        if hand_loss_as_one:
            decoder = dict(decoder, loss_fn=hand_as_one_mse)
        self.action_decoder = build_dit_flow(
            backbone,
            decoder,
            horizon=horizon,
            action_dim=action_dim,
            n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim,
        )
