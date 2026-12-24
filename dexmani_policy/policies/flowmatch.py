"""FlowMatch predicts actions from point clouds, robot state and optional image semantics."""

from dexmani_policy.common.actions import arm_hand_dims
from dexmani_policy.models.action.backbones.ditx import DiTX
from dexmani_policy.models.action.denoising.flow import RectifiedFlow
from dexmani_policy.models.obs.fusion.point_patch import PointPatchObsEncoder
from dexmani_policy.models.obs.fusion.semantic_point import SemanticPointObsEncoder
from dexmani_policy.policies.base import DenoisingPolicy


def hand_as_one_mse(prediction, target):
    """Match the weight of DQ-RISE's single hand rank while retaining every joint."""
    arm_dim, hand_dim = arm_hand_dims(target.shape[-1])
    arm, hand = (prediction - target).square().split((arm_dim, hand_dim), dim=-1)
    return (arm.sum(dim=-1) + hand.mean(dim=-1)).mean() / (arm_dim + 1)


class FlowMatchPolicy(DenoisingPolicy):
    supported_action_keys = ("action", "action_rotvec")
    supports_rtc = True

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False, hand_loss_as_one: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        if encoder["state_key"] == "joint_state" and action_dim != 19:
            raise ValueError("Joint-state FlowMatch requires the 7+12 joint action layout")

        encoder_cfg = dict(encoder)
        encoder_type = encoder_cfg.pop("type", "semantic_point")
        encoders = {"semantic_point": SemanticPointObsEncoder, "point_patch": PointPatchObsEncoder}
        self.obs_encoder = encoders[encoder_type](n_obs_steps=n_obs_steps, **encoder_cfg)
        action_backbone = DiTX(
            horizon=horizon, action_dim=action_dim, n_obs_steps=n_obs_steps,
            arm_dim=arm_hand_dims(action_dim)[0] if backbone["factorized"] else None,
            obs_token_dim=self.obs_encoder.out_dim, **backbone,
        )
        if hand_loss_as_one:
            decoder = dict(decoder, loss_fn=hand_as_one_mse)
        self.action_decoder = RectifiedFlow(action_backbone, **decoder)
