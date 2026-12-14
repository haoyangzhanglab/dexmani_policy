from dexmani_policy.agents.backbones.ditx import DiTX
from dexmani_policy.agents.decoders.flow_matching import build_ditx_flow
from dexmani_policy.agents.encoders.rgb_point import RGBPointEncoder
from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.common.observations import CALIBRATED_POINT_CLOUD_FIELDS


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

        obs_encoder = RGBPointEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_decoder = build_ditx_flow(DiTX, obs_encoder, horizon, action_dim, backbone, decoder)
        super().__init__(obs_encoder, action_decoder, horizon, n_obs_steps, center_rotvec=center_rotvec)
