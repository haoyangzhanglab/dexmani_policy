"""FlowMatch predicts actions from point tokens conditioned on robot state."""

from typing import Any

from torch import Tensor

from dexmani_policy.common.actions import arm_hand_dims
from dexmani_policy.models.action.backbones.ditx import DiTX
from dexmani_policy.models.action.denoising.flow import RectifiedFlow
from dexmani_policy.models.obs.point_tokens import PointTokenizer
from dexmani_policy.policies.base import DenoisingPolicy


def hand_as_one_mse(prediction: Tensor, target: Tensor) -> Tensor:
    """Match the weight of DQ-RISE's single hand rank while retaining every joint."""
    arm_dim, hand_dim = arm_hand_dims(target.shape[-1])
    arm_sq, hand_sq = (prediction - target).square().split((arm_dim, hand_dim), dim=-1)
    return (arm_sq.sum(dim=-1) + hand_sq.mean(dim=-1)).mean() / (arm_dim + 1)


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
        hand_loss_as_one: bool,
        center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        if encoder["state_key"] == "joint_state" and action_dim != 19:
            raise ValueError("Joint-state FlowMatch requires the 7+12 joint action layout")

        self.obs_encoder = PointTokenizer(n_obs_steps=n_obs_steps, **encoder)

        if hand_loss_as_one:
            decoder = dict(decoder, loss_fn=hand_as_one_mse)

        backbone_cfg = backbone.copy()
        factorized = backbone_cfg.pop("factorized")
        model = DiTX(
            horizon=horizon,
            action_dim=action_dim,
            n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim,
            arm_dim=arm_hand_dims(action_dim)[0] if factorized else None,
            **backbone_cfg,
        )
        self.action_decoder = RectifiedFlow(model, **decoder)
