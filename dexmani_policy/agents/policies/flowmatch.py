from __future__ import annotations

from dexmani_policy.agents.action_decoders.flow import build_ditx_flow
from dexmani_policy.agents.obs_encoder.rgb_point import RGBPointObservationEncoder
from dexmani_policy.agents.policies.base import Policy


class FlowMatch(Policy):
    required_identity_fields = frozenset({"point_cloud", "camera_intrinsic", "camera_extrinsic"})
    supports_rtc = True
    supported_action_keys = ("action", "action_rotvec")

    def __init__(
        self, horizon: int, n_obs_steps: int, n_action_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        if (encoder["state_key"] == "joint_state" or backbone["factorized"]) and action_dim != 19:
            raise ValueError("Joint-state and factorized FlowMatch require the 7+12 joint action layout")

        obs_encoder = RGBPointObservationEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_decoder = build_ditx_flow(
            horizon=horizon, action_dim=action_dim, n_obs_steps=n_obs_steps, obs_token_dim=obs_encoder.out_dim,
            backbone=backbone, decoder=decoder,
        )
        super().__init__(
            obs_encoder, action_decoder, horizon, n_obs_steps, n_action_steps, action_dim, center_rotvec=center_rotvec,
        )
