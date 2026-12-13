from __future__ import annotations

import torch

from dexmani_policy.agents.action_repr.codebook import HandStateCodebook
from dexmani_policy.agents.obs_encoder.rgb_point import RGBPointObservationEncoder
from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.agents.policies.flowmatch import build_ditx_flow
from dexmani_policy.common.config import CALIBRATED_POINT_CLOUD_FIELDS, arm_hand_dims


class DQRISE(Policy):
    required_identity_fields = CALIBRATED_POINT_CLOUD_FIELDS
    supported_action_keys = ("action", "action_rotvec")

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, num_codes: int,
        center_rotvec: bool = False,
    ) -> None:
        self.arm_dim, self.hand_dim = arm_hand_dims(action_dim)
        obs_encoder = RGBPointObservationEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_decoder = build_ditx_flow(obs_encoder, horizon, self.arm_dim + 1, backbone, decoder)
        super().__init__(obs_encoder, action_decoder, horizon, n_obs_steps, center_rotvec=center_rotvec)
        self.hand_codebook = HandStateCodebook(self.hand_dim, num_codes)

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        arm, hand = super().encode_actions(actions).split((self.arm_dim, self.hand_dim), dim=-1)
        return torch.cat((arm, self.hand_codebook.encode(hand)), dim=-1)

    def decode_actions(self, prediction: torch.Tensor) -> torch.Tensor:
        arm = prediction[..., :-1]
        hand = self.hand_codebook.decode(prediction[..., -1])
        return super().decode_actions(torch.cat((arm, hand), dim=-1))
