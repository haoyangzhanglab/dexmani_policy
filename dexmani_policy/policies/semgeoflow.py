"""SemGeoFlow with spatial XYZRGB patches and per-frame robot state."""

from typing import Any

import torch
from torch import nn

from dexmani_policy.models.obs.pointcloud.transformer import RGBResidualPatchTokenizer, SpatialTransformer
from dexmani_policy.models.obs.proprio import StateEncoder, fuse_frame_tokens
from dexmani_policy.policies.maniflow import ManiFlowPolicy


class SemGeoFlowObsEncoder(nn.Module):
    """Append the same-frame state to every spatial patch token."""

    def __init__(
        self,
        pc_dim: int,
        state_dim: int,
        n_obs_steps: int,
        *,
        state_key: str,
        state_out_dim: int,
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
        self.patch_encoder = RGBResidualPatchTokenizer(n_obs_steps, appearance_dropout_prob, **patch, **appearance)
        self.spatial_encoder = SpatialTransformer(channels=self.patch_encoder.out_dim, **spatial)
        self.state_encoder = StateEncoder(state_dim, state_out_dim)
        self.out_dim = self.spatial_encoder.out_dim + self.state_encoder.out_dim

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        patches, centers = self.patch_encoder(obs["point_cloud"])
        scene = self.spatial_encoder(patches, centers)
        state = self.state_encoder(obs[self.state_key])
        return fuse_frame_tokens(scene, state, self.n_obs_steps).flatten(1, 2)


class SemGeoFlowPolicy(ManiFlowPolicy):
    """Reuse ManiFlow with local XYZ patches and a learned color residual."""

    encoder_class = SemGeoFlowObsEncoder
