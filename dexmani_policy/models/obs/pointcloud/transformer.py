"""Local point patches and spatial attention over their 3D centers."""

import torch
import torch.nn.functional as F
from torch import nn

from dexmani_policy.common.validation import positive_float, positive_int
from dexmani_policy.models.embeddings import RotaryPosEmb3D, apply_rotary_pos_emb
from dexmani_policy.models.layers import build_mlp, merge_heads, split_projections

from .sampling import sample_point_patches


def pool_patch(features: torch.Tensor) -> torch.Tensor:
    return torch.cat((features.mean(dim=2), features.amax(dim=2)), dim=-1)


class LocalGeometryEmbedding(nn.Module):
    """Encode relative XYZ with a shared point MLP and patch-wise mean and max pooling."""

    def __init__(self, channels: int, geometry_scale: float, local_hidden_dim: int) -> None:
        super().__init__()
        self.geometry_scale = positive_float(geometry_scale, "geometry_scale")
        self.point_mlp = build_mlp([3, local_hidden_dim, local_hidden_dim], activate_last=True)
        self.projection = nn.Linear(2 * local_hidden_dim, channels)

    def forward(self, xyz: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        relative_xyz = (xyz - centers.unsqueeze(2)) / self.geometry_scale
        return self.projection(pool_patch(self.point_mlp(relative_xyz)))


class RGBResidualPatchTokenizer(nn.Module):
    """Add a zero-initialized color residual to each local geometry and center embedding."""

    def __init__(
        self,
        n_obs_steps: int,
        appearance_dropout_prob: float,
        *,
        channels: int,
        num_points: int,
        num_patches: int,
        group_size: int,
        fps_random_start: bool,
        geometry_scale: float,
        local_hidden_dim: int,
        rgb_hidden_dim: int,
        rgb_feature_dim: int,
    ) -> None:
        super().__init__()
        if not 0 <= appearance_dropout_prob <= 1:
            raise ValueError("appearance_dropout_prob must be in [0, 1]")
        self.out_dim = channels
        self.n_obs_steps = n_obs_steps
        self.appearance_dropout_prob = appearance_dropout_prob
        self.num_patches = num_patches
        self.group_size = group_size
        self.num_points = num_points
        self.fps_random_start = fps_random_start

        self.geometry_embedding = LocalGeometryEmbedding(channels, geometry_scale, local_hidden_dim)
        self.position_embedding = build_mlp([3, 128, channels], normalize=False)
        self.rgb_mlp = build_mlp([6, rgb_hidden_dim, rgb_feature_dim], activate_last=True)
        self.rgb_projection = nn.Linear(2 * rgb_feature_dim, channels)
        nn.init.zeros_(self.rgb_projection.weight)
        nn.init.zeros_(self.rgb_projection.bias)

    def check_point_count(self, available: int) -> None:
        """Check both the FPS centers and the number of KNN candidates."""
        required = max(self.num_patches, self.group_size)
        if min(available, self.num_points) < required:
            raise ValueError(f"point_cloud: encoder requires at least {required} points")

    def forward(self, pointcloud: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        patches, centers = sample_point_patches(
            pointcloud,
            self.num_points,
            self.num_patches,
            self.group_size,
            random_start=self.training and self.fps_random_start,
        )
        xyz, rgb = patches.split(3, dim=-1)
        geometry = self.geometry_embedding(xyz, centers) + self.position_embedding(centers)
        deviations = rgb - rgb.mean(dim=2, keepdim=True)
        features = self.rgb_mlp(torch.cat((rgb, deviations), dim=-1))
        residual = self.rgb_projection(pool_patch(features))
        if self.training and self.appearance_dropout_prob:
            # One decision per observation window, shared across frames, patches and channels.
            residual = residual.unflatten(0, (-1, self.n_obs_steps))
            keep = torch.rand((residual.shape[0], 1, 1, 1), device=residual.device) >= self.appearance_dropout_prob
            residual = (residual * keep).flatten(0, 1)
        return geometry + residual, centers


class SpatialTransformerBlock(nn.Module):
    """Global Pre-LN attention with Q/K normalization before 3D RoPE."""

    def __init__(self, channels: int, num_heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = channels // num_heads
        self.norm1 = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.q_norm = nn.LayerNorm(head_dim)
        self.k_norm = nn.LayerNorm(head_dim)
        self.projection = nn.Linear(channels, channels)
        self.norm2 = nn.LayerNorm(channels)
        hidden_dim = int(channels * mlp_ratio)
        if hidden_dim < 1:
            raise ValueError("Spatial attention requires a nonempty feed-forward layer")
        self.ffn = build_mlp([channels, hidden_dim, channels], normalize=False)
        self.attention_gain = nn.Parameter(torch.full((channels,), 0.1))
        self.ffn_gain = nn.Parameter(torch.full((channels,), 0.1))

    def forward(self, tokens: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        q, k, v = split_projections(self.qkv(self.norm1(tokens)), self.num_heads, count=3)
        q = apply_rotary_pos_emb(self.q_norm(q), phase)
        k = apply_rotary_pos_emb(self.k_norm(k), phase)
        update = F.scaled_dot_product_attention(q, k, v)
        tokens = torch.addcmul(tokens, self.attention_gain.to(tokens.dtype), self.projection(merge_heads(update)))
        return torch.addcmul(tokens, self.ffn_gain.to(tokens.dtype), self.ffn(self.norm2(tokens)))


class SpatialTransformer(nn.Module):
    """Apply dense self-attention with shared metric 3D RoPE, preserving every patch token."""

    def __init__(
        self, channels: int, depth: int, num_heads: int, mlp_ratio: float, rope_scale: float, rope_base: float
    ) -> None:
        super().__init__()
        self.out_dim = channels
        positive_int(depth, "depth")
        self.rope = RotaryPosEmb3D(channels // num_heads, rope_scale, rope_base)
        self.blocks = nn.ModuleList(SpatialTransformerBlock(channels, num_heads, mlp_ratio) for _ in range(depth))
        self.norm = nn.LayerNorm(channels)

    def forward(self, tokens: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
        phase = self.rope(xyz)
        for block in self.blocks:
            tokens = block(tokens, phase)
        return self.norm(tokens)
