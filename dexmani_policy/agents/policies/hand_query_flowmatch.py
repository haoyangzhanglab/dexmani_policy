from __future__ import annotations

from dexmani_policy.agents.action_decoders.backbones.ditx import DiTX
from dexmani_policy.agents.obs_encoder.hand_query import (
    GeometryAwareHandQueryObservationEncoder,
)
from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.agents.policies.flowmatch import build_ditx_flow


class HandQueryFlowMatch(Policy):
    """Flow matching with spatial hand queries and optional fingertip force conditioning."""

    include_scene = False
    backbone_class: type[DiTX] = DiTX
    required_identity_fields = frozenset({"point_cloud", "eef_pose", "fingertip_xyz", "finger_tactile_force"})
    supports_rtc = True
    supported_action_keys = ("action",)

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict,
    ) -> None:
        if action_dim != 19:
            raise ValueError(f"{type(self).__name__} requires joint action=7+12")

        obs_encoder = GeometryAwareHandQueryObservationEncoder(
            n_obs_steps=n_obs_steps, include_scene=self.include_scene, **encoder,
        )
        action_decoder = build_ditx_flow(
            obs_encoder, horizon, action_dim, backbone, decoder, backbone_class=self.backbone_class,
        )
        super().__init__(obs_encoder, action_decoder, horizon, n_obs_steps)
