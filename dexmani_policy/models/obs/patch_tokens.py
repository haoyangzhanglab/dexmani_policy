"""Spatial patch attention and same-frame state fusion."""

from typing import Any

from torch import Tensor, nn

from dexmani_policy.models.obs.pointcloud.patch import AdaptivePatchTokenizer
from dexmani_policy.models.obs.pointcloud.spatial import SpatialTransformer
from dexmani_policy.models.obs.proprio import StateEncoder, fuse_frame_tokens


class PatchStateEncoder(nn.Module):
    """Fuse state within each frame before flattening [B, T, P, D] to [B, T*P, D]."""

    def __init__(
        self,
        pc_dim: int,
        state_dim: int,
        n_obs_steps: int,
        *,
        state_key: str,
        state_out_dim: int,
        state_dropout_prob: float,
        patch: dict[str, Any],
        spatial: dict[str, Any],
    ) -> None:
        super().__init__()
        self.n_obs_steps = n_obs_steps
        self.state_key = state_key

        self.patch_encoder = AdaptivePatchTokenizer(pc_dim, **patch)
        self.spatial_encoder = SpatialTransformer(channels=self.patch_encoder.out_dim, **spatial)
        self.state_encoder = StateEncoder(state_dim, state_out_dim, n_obs_steps, state_dropout_prob)
        self.out_dim = self.spatial_encoder.out_dim + self.state_encoder.out_dim

    def forward(self, obs: dict[str, Tensor]) -> Tensor:
        patch_tokens, centers = self.patch_encoder(obs["point_cloud"])
        scene_tokens = self.spatial_encoder(patch_tokens, centers)

        state_features = self.state_encoder(obs[self.state_key])
        frame_tokens = fuse_frame_tokens(scene_tokens, state_features, self.n_obs_steps)
        return frame_tokens.flatten(1, 2)
