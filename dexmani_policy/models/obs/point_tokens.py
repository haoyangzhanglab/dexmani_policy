"""PointNet tokens with per-frame robot state for DiT-X, SAT and HanToken."""

from typing import Any

import torch
from einops import rearrange
from torch import nn

from dexmani_policy.models.obs.pointcloud.pointnet import GlobalPointNetEncoder, PointNetTokenEncoder
from dexmani_policy.models.obs.pointcloud.sampling import subsample_points
from dexmani_policy.models.obs.proprio import StateEncoder, fuse_frame_tokens


class PointTokenizer(nn.Module):
    """Fuse [B*T, N, C] point clouds with the robot state of each frame.

    Each of the K retained points gets a copy of the same-frame state
    embedding. Tokens are returned in frame-major order [B, T*K, D].
    """

    def __init__(
        self,
        pc_dim: int,
        state_dim: int,
        num_points: int,
        n_obs_steps: int,
        state_out_dim: int,
        state_dropout_prob: float,
        pc_out_dim: int,
        fps_random_start: bool,
        state_key: str,
    ) -> None:
        super().__init__()
        self.pc_encoder = PointNetTokenEncoder(pc_dim, pc_out_dim)
        self.state_key = state_key
        self.state_encoder = StateEncoder(state_dim, state_out_dim, n_obs_steps, state_dropout_prob)
        self.num_points = num_points
        self.n_obs_steps = n_obs_steps
        self.fps_random_start = fps_random_start
        self.out_dim = self.pc_encoder.out_dim + self.state_encoder.out_dim

    def encode_frames(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        sampled_points = subsample_points(
            obs["point_cloud"], self.num_points, random_start=self.training and self.fps_random_start
        )
        return fuse_frame_tokens(
            self.pc_encoder(sampled_points), self.state_encoder(obs[self.state_key]), self.n_obs_steps
        )

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.encode_frames(obs).flatten(1, 2)


class ProjectedPointTokenizer(PointTokenizer):
    """SAT and HanToken need the projection and frame embeddings that DiT-X adds internally."""

    def __init__(self, n_obs_steps: int, hidden_dim: int, *, global_scene_token: bool = False, **encoder: Any) -> None:
        super().__init__(n_obs_steps=n_obs_steps, **encoder)
        self.projection = nn.Linear(self.out_dim, hidden_dim)
        self.out_dim = hidden_dim
        self.frame_embedding = nn.Parameter(torch.zeros(1, n_obs_steps, 1, hidden_dim))
        self.scene_pointnet = GlobalPointNetEncoder(3, hidden_dim) if global_scene_token else None

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = self.projection(self.encode_frames(obs))
        if self.scene_pointnet is not None:
            # Each frame starts with its global XYZ token, followed by its sampled point tokens.
            scene_token = self.scene_pointnet(obs["point_cloud"][..., :3])
            scene_token = rearrange(scene_token, "(b t) d -> b t 1 d", t=self.n_obs_steps)
            tokens = torch.cat((scene_token, tokens), dim=2)

        return (tokens + self.frame_embedding.to(tokens.dtype)).flatten(1, 2)
