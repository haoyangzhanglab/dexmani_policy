"""Fuse spatial point-cloud patches with robot state at each observation step."""

from typing import Any

from torch import Tensor, nn

from dexmani_policy.models.obs.pointcloud.patch import PatchTokenizer
from dexmani_policy.models.obs.pointcloud.spatial import SpatialTransformer
from dexmani_policy.models.obs.proprio import StateEncoder, fuse_frame_tokens


class PatchStateEncoder(nn.Module):
    """Attend within each frame, then fuse state into [B, T*P, D] patch tokens."""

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
        appearance: dict[str, Any],
        appearance_dropout_prob: float,
        spatial: dict[str, Any],
    ) -> None:
        super().__init__()
        if pc_dim != 6:
            raise ValueError("SemGeoFlow requires pc_dim=6 (XYZRGB)")
        self.n_obs_steps = n_obs_steps
        self.state_key = state_key
        self.patch_encoder = PatchTokenizer(n_obs_steps, appearance_dropout_prob, **patch, **appearance)
        self.spatial_encoder = SpatialTransformer(channels=self.patch_encoder.out_dim, **spatial)
        self.state_encoder = StateEncoder(state_dim, state_out_dim, n_obs_steps, state_dropout_prob)
        self.out_dim = self.spatial_encoder.out_dim + self.state_encoder.out_dim

    def forward(self, obs: dict[str, Tensor]) -> Tensor:
        patches, centers = self.patch_encoder(obs["point_cloud"])
        scene_tokens = self.spatial_encoder(patches, centers)
        state_features = self.state_encoder(obs[self.state_key])
        return fuse_frame_tokens(scene_tokens, state_features, self.n_obs_steps).flatten(1, 2)
