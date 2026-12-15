"""DQ-RISE jointly generates the arm trajectory and a continuous hand-pose rank."""

import torch

from dexmani_policy.common.actions import arm_hand_dims
from dexmani_policy.common.observations import CALIBRATED_POINT_CLOUD_FIELDS
from dexmani_policy.models.action.backbones.ditx import DiTX
from dexmani_policy.models.action.denoising.flow import RectifiedFlow
from dexmani_policy.models.action.hand_codec.codebook import HandStateCodebook
from dexmani_policy.models.obs.fusion.rgb_point import RGBPointObsEncoder
from dexmani_policy.policies.base import DenoisingPolicy


class DQRISEPolicy(DenoisingPolicy):
    supported_action_keys = ("action", "action_rotvec")
    required_identity_fields = CALIBRATED_POINT_CLOUD_FIELDS

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, num_codes: int,
        center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        self.arm_dim, self.hand_dim = arm_hand_dims(action_dim)
        self.obs_encoder = RGBPointObsEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_backbone = DiTX(
            horizon=horizon, action_dim=self.arm_dim + 1, arm_dim=self.arm_dim, n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim, **backbone,
        )
        self.action_decoder = RectifiedFlow(action_backbone, **decoder)
        self.hand_codebook = HandStateCodebook(self.hand_dim, num_codes)

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        arm, hand = self.normalize_actions(actions).split((self.arm_dim, self.hand_dim), dim=-1)
        return torch.cat((arm, self.hand_codebook.encode(hand)), dim=-1)

    def decode_actions(self, prediction: torch.Tensor) -> torch.Tensor:
        arm = prediction[..., :-1]
        hand = self.hand_codebook.decode(prediction[..., -1])
        return self.unnormalize_actions(torch.cat((arm, hand), dim=-1))

    def compute_loss(self, batch: dict):
        cond = self.encode_obs(batch["obs"])
        encoded_actions = self.encode_actions(batch["action"])
        return self.action_decoder.compute_loss(cond, encoded_actions)
