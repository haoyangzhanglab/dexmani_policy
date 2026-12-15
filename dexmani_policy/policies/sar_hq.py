"""Hand queries with action-conditioned retrieval from scene patches."""

import torch

from dexmani_policy.models.action.backbones.dual_crossattn_ditx import DualCrossAttentionDiTX
from dexmani_policy.models.action.denoising.flow import RectifiedFlow
from dexmani_policy.models.obs.fusion.hand_query import HandQueryObsEncoder
from dexmani_policy.policies.base import DenoisingPolicy


class SARHQObsEncoder(HandQueryObsEncoder):
    """Pack each frame as wrist, fingertips, then scene patches, with XYZ on every token."""

    def __init__(self, **encoder) -> None:
        super().__init__(**encoder)
        self.out_dim += 3

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        hand_tokens, hand_xyz, scene_tokens, scene_xyz = self.encode_hand_and_scene(obs)
        hand = torch.cat((hand_tokens, hand_xyz), dim=-1)
        scene = torch.cat((scene_tokens, scene_xyz), dim=-1)
        obs_tokens = torch.cat((hand, scene), dim=1)
        return obs_tokens.unflatten(0, (-1, self.n_obs_steps)).flatten(1, 2)


class SARHQPolicy(DenoisingPolicy):
    supported_action_keys = ("action",)
    supports_rtc = True
    required_identity_fields = frozenset({"point_cloud", "eef_pose", "fingertip_xyz", "finger_tactile_force"})

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict,
    ) -> None:
        super().__init__(horizon, n_obs_steps)
        if action_dim != 19:
            raise ValueError("SARHQPolicy requires joint action=7+12")

        self.obs_encoder = SARHQObsEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_backbone = DualCrossAttentionDiTX(
            horizon=horizon, action_dim=action_dim, arm_dim=7, n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim, **backbone,
        )
        self.action_decoder = RectifiedFlow(action_backbone, **decoder)

    @staticmethod
    def observation_fields(fields, encoder):
        if encoder["use_tactile"]:
            return fields
        return [key for key in fields if key != "finger_tactile_force"]

    def compute_loss(self, batch: dict):
        cond = self.encode_obs(batch["obs"])
        normalized_actions = self.normalize_actions(batch["action"])
        return self.action_decoder.compute_loss(cond, normalized_actions)
