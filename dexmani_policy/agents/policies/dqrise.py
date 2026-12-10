from __future__ import annotations

import torch

from dexmani_policy.agents.action_decoders.flow import build_ditx_flow
from dexmani_policy.agents.hand_prior.codebook import HandStateCodebook
from dexmani_policy.agents.obs_encoder.rgb_point import RGBPointObservationEncoder
from dexmani_policy.agents.policies.base import Policy


class DQRISE(Policy):
    required_identity_fields = frozenset({"point_cloud", "camera_intrinsic", "camera_extrinsic"})
    supported_action_keys = ("action",)
    arm_dim = 7
    hand_dim = 12
    decoder_action_dim = arm_dim + 1

    def __init__(
        self, horizon: int, n_obs_steps: int, n_action_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, num_codes: int,
    ) -> None:
        if action_dim != self.arm_dim + self.hand_dim:
            raise ValueError("DQ-RISE requires 7 arm joints and 12 hand joints")

        obs_encoder = RGBPointObservationEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_decoder = build_ditx_flow(
            horizon=horizon, action_dim=self.decoder_action_dim, n_obs_steps=n_obs_steps, obs_token_dim=obs_encoder.out_dim,
            backbone=backbone, decoder=decoder,
        )
        super().__init__(obs_encoder, action_decoder, horizon, n_obs_steps, n_action_steps, action_dim)
        self.hand_codebook = HandStateCodebook(self.hand_dim, num_codes)

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        normalized = self.normalizer["action"].normalize(actions)
        arm = normalized[..., : self.arm_dim]
        rank = self.hand_codebook.encode(normalized[..., self.arm_dim :])
        return torch.cat((arm, rank), dim=-1)

    def decode_actions(self, prediction: torch.Tensor) -> torch.Tensor:
        arm = prediction[..., : self.arm_dim]
        hand = self.hand_codebook.decode(prediction[..., -1])
        return self.normalizer["action"].unnormalize(torch.cat((arm, hand), dim=-1))

    def extra_repr(self) -> str:
        return (
            f"action_dim={self.action_dim}, arm_dim={self.arm_dim}, "
            f"hand_dim={self.hand_dim}, "
            f"decoder_action_dim={self.decoder_action_dim}, "
            f"codes={self.hand_codebook.num_codes}"
        )
