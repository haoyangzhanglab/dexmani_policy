from __future__ import annotations

from dexmani_policy.agents.action_decoders.backbones.ditx import DiTX
from dexmani_policy.agents.action_decoders.flow import RectifiedFlow
from dexmani_policy.agents.obs_encoder.hand_query import (
    GeometryAwareHandQueryObservationEncoder,
)
from dexmani_policy.agents.policies.base import Policy


class HandQueryFlowMatch(Policy):
    """Flow-matching policy conditioned on geometry-aware, tactile-modulated hand queries."""

    encoder_class: type[GeometryAwareHandQueryObservationEncoder] = GeometryAwareHandQueryObservationEncoder
    backbone_class: type[DiTX] = DiTX
    required_identity_fields = frozenset({"point_cloud", "eef_pose", "fingertip_xyz", "finger_tactile_force"})
    supports_rtc = True
    supported_action_keys = ("action",)

    def __init__(
        self, horizon: int, n_obs_steps: int, n_action_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict,
    ) -> None:
        if action_dim != 19:
            raise ValueError(f"{type(self).__name__} requires joint action=7+12")

        obs_encoder = self.encoder_class(n_obs_steps=n_obs_steps, **encoder)
        model = self.backbone_class(
            horizon=horizon, action_dim=action_dim, n_obs_steps=n_obs_steps, obs_token_dim=obs_encoder.out_dim,
            **backbone,
        )
        action_decoder = RectifiedFlow(model, share_context_kv=True, **decoder)
        super().__init__(obs_encoder, action_decoder, horizon, n_obs_steps, n_action_steps, action_dim)
