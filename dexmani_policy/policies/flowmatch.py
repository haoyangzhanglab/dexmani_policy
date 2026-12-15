"""FlowMatch predicts actions from calibrated RGB, local point clouds and robot state."""

from dexmani_policy.common.actions import arm_hand_dims
from dexmani_policy.common.observations import CALIBRATED_POINT_CLOUD_FIELDS
from dexmani_policy.models.action.backbones.ditx import DiTX
from dexmani_policy.models.action.denoising.flow import RectifiedFlow
from dexmani_policy.models.obs.fusion.rgb_point import RGBPointObsEncoder
from dexmani_policy.policies.base import DenoisingPolicy


class FlowMatchPolicy(DenoisingPolicy):
    supported_action_keys = ("action", "action_rotvec")
    supports_rtc = True
    required_identity_fields = CALIBRATED_POINT_CLOUD_FIELDS

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        if encoder["state_key"] == "joint_state" and action_dim != 19:
            raise ValueError("Joint-state FlowMatch requires the 7+12 joint action layout")

        self.obs_encoder = RGBPointObsEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_backbone = DiTX(
            horizon=horizon, action_dim=action_dim, n_obs_steps=n_obs_steps,
            arm_dim=arm_hand_dims(action_dim)[0] if backbone["factorized"] else None,
            obs_token_dim=self.obs_encoder.out_dim, **backbone,
        )
        self.action_decoder = RectifiedFlow(action_backbone, **decoder)

    def compute_loss(self, batch: dict):
        cond = self.encode_obs(batch["obs"])
        normalized_actions = self.normalize_actions(batch["action"])
        return self.action_decoder.compute_loss(cond, normalized_actions)
