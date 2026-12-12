from __future__ import annotations

import torch

from dexmani_policy.agents.action_decoders.flow import build_ditx_flow
from dexmani_policy.agents.hand_prior.codebook import HandStateCodebook
from dexmani_policy.agents.obs_encoder.rgb_point import RGBPointObservationEncoder
from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.common.config import arm_hand_dims


class DQRISE(Policy):
    required_identity_fields = frozenset({"point_cloud", "camera_intrinsic", "camera_extrinsic"})
    supported_action_keys = ("action", "action_rotvec")

    def __init__(
        self, horizon: int, n_obs_steps: int, n_action_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, num_codes: int,
        center_rotvec: bool = False,
    ) -> None:
        self.arm_dim, self.hand_dim = arm_hand_dims(action_dim)
        obs_encoder = RGBPointObservationEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_decoder = build_ditx_flow(
            horizon=horizon, action_dim=self.decoder_action_dim, n_obs_steps=n_obs_steps, obs_token_dim=obs_encoder.out_dim,
            backbone=backbone, decoder=decoder,
        )
        super().__init__(
            obs_encoder, action_decoder, horizon, n_obs_steps, n_action_steps, action_dim, center_rotvec=center_rotvec,
        )
        self.hand_codebook = HandStateCodebook(self.hand_dim, num_codes)

    @property
    def decoder_action_dim(self) -> int:
        return self.arm_dim + 1

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        arm, hand = super().encode_actions(actions).split((self.arm_dim, self.hand_dim), dim=-1)
        return torch.cat((arm, self.hand_codebook.encode(hand)), dim=-1)

    def decode_actions(self, prediction: torch.Tensor) -> torch.Tensor:
        arm = prediction[..., :-1]
        hand = self.hand_codebook.decode(prediction[..., -1])
        return super().decode_actions(torch.cat((arm, hand), dim=-1))

    def extra_repr(self) -> str:
        return (
            f"action_dim={self.action_dim}, arm_dim={self.arm_dim}, "
            f"hand_dim={self.hand_dim}, "
            f"decoder_action_dim={self.decoder_action_dim}, "
            f"codes={self.hand_codebook.num_codes}"
        )
