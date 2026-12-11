from __future__ import annotations

from dexmani_policy.agents.action_decoders.flow import build_ditx_flow
from dexmani_policy.agents.obs_encoder.glhq.encoder import GLHQObservationEncoder
from dexmani_policy.agents.policies.base import Policy


class GLHQFlowMatch(Policy):
    """Flow-matching policy conditioned on global RGB, local hand and proprioceptive tokens."""

    required_identity_fields = frozenset({"point_cloud", "eef_pose", "fingertip_xyz", "finger_tactile_force"})
    supports_rtc = True
    supported_action_keys = ("action",)

    def __init__(
        self, horizon: int, n_obs_steps: int, n_action_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict,
    ) -> None:
        if action_dim != 19:
            raise ValueError("GLHQFlowMatch requires joint action=7+12")

        obs_encoder = GLHQObservationEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_decoder = build_ditx_flow(
            horizon=horizon, action_dim=action_dim, n_obs_steps=n_obs_steps, obs_token_dim=obs_encoder.out_dim,
            backbone=backbone, decoder=decoder,
        )
        super().__init__(obs_encoder, action_decoder, horizon, n_obs_steps, n_action_steps, action_dim)
