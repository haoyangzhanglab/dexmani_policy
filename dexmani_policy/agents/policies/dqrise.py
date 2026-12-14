import torch

from dexmani_policy.agents.action_repr.codebook import HandStateCodebook
from dexmani_policy.agents.backbones.ditx import DiTX
from dexmani_policy.agents.decoders.flow_matching import build_ditx_flow
from dexmani_policy.agents.encoders.rgb_point import RGBPointEncoder
from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.common.actions import arm_hand_dims
from dexmani_policy.common.observations import CALIBRATED_POINT_CLOUD_FIELDS


class DQRISE(Policy):
    required_identity_fields = CALIBRATED_POINT_CLOUD_FIELDS
    supported_action_keys = ("action", "action_rotvec")

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, num_codes: int,
        center_rotvec: bool = False,
    ) -> None:
        self.arm_dim, self.hand_dim = arm_hand_dims(action_dim)
        obs_encoder = RGBPointEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_decoder = build_ditx_flow(DiTX, obs_encoder, horizon, self.arm_dim + 1, backbone, decoder)
        super().__init__(obs_encoder, action_decoder, horizon, n_obs_steps, center_rotvec=center_rotvec)
        self.hand_codebook = HandStateCodebook(self.hand_dim, num_codes)

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        arm, hand = super().encode_actions(actions).split((self.arm_dim, self.hand_dim), dim=-1)
        return torch.cat((arm, self.hand_codebook.encode(hand)), dim=-1)

    def decode_actions(self, prediction: torch.Tensor) -> torch.Tensor:
        arm = prediction[..., :-1]
        hand = self.hand_codebook.decode(prediction[..., -1])
        return super().decode_actions(torch.cat((arm, hand), dim=-1))
