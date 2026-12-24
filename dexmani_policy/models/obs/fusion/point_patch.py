"""Point patches and one robot state token per frame, without image observations."""

import torch
from torch import nn

from dexmani_policy.models.layers import WEIGHT_INIT_STD, StateEncoder
from dexmani_policy.models.obs.pointcloud.transformer import ContextPointPatchTokenizer, SpatialTransformer


class PointPatchObsEncoder(nn.Module):
    def __init__(
        self, pc_dim: int, state_dim: int, n_obs_steps: int, *,
        patch: dict, spatial: dict, state_key: str,
    ) -> None:
        super().__init__()
        self.n_obs_steps = n_obs_steps
        self.state_key = state_key
        self.patch_encoder = ContextPointPatchTokenizer(input_channels=pc_dim, **patch)
        self.spatial_encoder = SpatialTransformer(channels=self.patch_encoder.out_dim, **spatial)
        self.out_dim = self.spatial_encoder.out_dim
        self.state_encoder = StateEncoder(state_dim, self.out_dim)
        self.token_type_embedding = nn.Parameter(torch.empty(1, 2, self.out_dim))
        nn.init.normal_(self.token_type_embedding, std=WEIGHT_INIT_STD)
        self.token_norm = nn.LayerNorm(self.out_dim)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return [B, T*(M+1), D] with the state token last in each frame."""
        patches, centers = self.patch_encoder(obs["point_cloud"])
        scene = self.spatial_encoder(patches, centers)
        state = self.state_encoder(obs[self.state_key]).unsqueeze(1)
        scene = scene + self.token_type_embedding[:, :1].to(scene.dtype)
        state = state + self.token_type_embedding[:, 1:].to(state.dtype)
        tokens = self.token_norm(torch.cat((scene, state), dim=1))
        return tokens.unflatten(0, (-1, self.n_obs_steps)).flatten(1, 2)
