from __future__ import annotations

from dexmani_policy.agents.action_decoders.backbones.ditx import DiTX
from dexmani_policy.agents.action_decoders.flow import RectifiedFlow
from dexmani_policy.agents.obs_encoder.rgb_point import RGBPointObservationEncoder
from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.common.config import CALIBRATED_POINT_CLOUD_FIELDS


def build_ditx_flow(obs_encoder, horizon, action_dim, backbone, decoder, *, backbone_class=DiTX):
    model = backbone_class(
        horizon=horizon, action_dim=action_dim, n_obs_steps=obs_encoder.n_obs_steps,
        obs_token_dim=obs_encoder.out_dim, **backbone,
    )
    return RectifiedFlow(model, share_context_kv=True, **decoder)


class FlowMatch(Policy):
    required_identity_fields = CALIBRATED_POINT_CLOUD_FIELDS
    supports_rtc = True
    supported_action_keys = ("action", "action_rotvec")

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        if encoder["state_key"] == "joint_state" and action_dim != 19:
            raise ValueError("Joint-state FlowMatch requires the 7+12 joint action layout")

        obs_encoder = RGBPointObservationEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_decoder = build_ditx_flow(obs_encoder, horizon, action_dim, backbone, decoder)
        super().__init__(obs_encoder, action_decoder, horizon, n_obs_steps, center_rotvec=center_rotvec)
