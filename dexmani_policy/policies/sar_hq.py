"""Hand queries with action-conditioned retrieval from scene patches."""

import torch

from dexmani_policy.models.action.backbones.dual_crossattn_ditx import DualCrossAttentionDiTX
from dexmani_policy.models.obs.fusion.hand_query import HandQueryObsEncoder
from dexmani_policy.policies.hand_query import HandQueryPolicy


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


class SARHQPolicy(HandQueryPolicy):
    encoder_class = SARHQObsEncoder
    backbone_class = DualCrossAttentionDiTX
