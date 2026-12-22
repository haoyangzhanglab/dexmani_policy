"""Local point patches and spatial attention over their 3D centers."""

import torch
import torch.nn.functional as F
from torch import nn

from dexmani_policy.common.validation import positive_float, positive_int
from dexmani_policy.models.embeddings import RotaryPosEmb3D, apply_rotary_pos_emb
from dexmani_policy.models.layers import build_mlp

from .sampling import gather_points, sample_knn_patches, subsample_points


class LocalGeometryEmbedding(nn.Module):
    """Encode relative XYZ with a shared point MLP and patch-wise mean and max pooling."""

    def __init__(self, channels: int, geometry_scale: float, local_hidden_dim: int) -> None:
        super().__init__()
        self.geometry_scale = positive_float(geometry_scale, "geometry_scale")
        self.point_mlp = build_mlp([3, local_hidden_dim, local_hidden_dim], activate_last=True)
        self.projection = nn.Linear(2 * local_hidden_dim, channels)

    def forward(
        self, points: torch.Tensor, centers: torch.Tensor, neighbors: torch.Tensor,
    ) -> torch.Tensor:
        grouped_points = gather_points(points, neighbors)
        relative_xyz = (grouped_points - centers.unsqueeze(2)) / self.geometry_scale
        features = self.point_mlp(relative_xyz)
        pooled = torch.cat((features.mean(dim=2), features.amax(dim=2)), dim=-1)
        return self.projection(pooled)


class PointPatchTokenizer(nn.Module):
    """Add absolute FPS center embeddings to local geometry tokens from XYZ patches."""

    def __init__(
        self, input_channels: int, channels: int, num_patches: int, group_size: int,
        geometry_scale: float, fps_random_start: bool, local_hidden_dim: int,
        *, num_points: int,
    ) -> None:
        super().__init__()
        if input_channels != 3:
            raise ValueError("PointPatchTokenizer requires input_channels=3 (XYZ)")
        self.out_dim = channels
        self.num_patches = num_patches
        self.group_size = group_size
        self.num_points = num_points
        self.fps_random_start = fps_random_start

        self.geometry_embedding = LocalGeometryEmbedding(channels, geometry_scale, local_hidden_dim)
        self.position_embedding = build_mlp([3, 128, channels], normalize=False)

    def forward(self, pointcloud: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        random_start = self.training and self.fps_random_start
        with torch.autocast(device_type=pointcloud.device.type, enabled=False):
            points = subsample_points(pointcloud, self.num_points, random_start=random_start)
            centers, neighbors = sample_knn_patches(
                points, self.num_patches, self.group_size, random_start=random_start,
            )

        local = self.geometry_embedding(points, centers, neighbors)
        tokens = local + self.position_embedding(centers)
        return tokens, centers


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
        self.ffn = build_mlp([channels, hidden_dim, channels], normalize=False)
        self.attention_gain = nn.Parameter(torch.full((channels,), 0.1))
        self.ffn_gain = nn.Parameter(torch.full((channels,), 0.1))

    def forward(self, tokens: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(self.norm1(tokens)).unflatten(-1, (3, self.num_heads, -1))
        q, k, v = qkv.transpose(1, 3).unbind(2)
        q = apply_rotary_pos_emb(self.q_norm(q), cos, sin)
        k = apply_rotary_pos_emb(self.k_norm(k), cos, sin)
        update = F.scaled_dot_product_attention(q, k, v)
        update = update.transpose(1, 2).flatten(2)

        tokens = tokens + self.attention_gain.to(tokens.dtype) * self.projection(update)
        return tokens + self.ffn_gain.to(tokens.dtype) * self.ffn(self.norm2(tokens))


class SpatialTransformer(nn.Module):
    """Apply dense self-attention with shared metric 3D RoPE, preserving every patch token."""

    def __init__(
        self, channels: int, depth: int, num_heads: int,
        mlp_ratio: float, rope_scale: float, rope_base: float,
    ) -> None:
        super().__init__()
        self.out_dim = channels
        positive_int(depth, "depth")
        if num_heads <= 0 or channels % num_heads:
            raise ValueError("channels must be divisible by a positive num_heads")
        if int(channels * mlp_ratio) < 1:
            raise ValueError("mlp_ratio must produce a positive hidden dimension")
        self.rope = RotaryPosEmb3D(channels // num_heads, rope_scale, rope_base)
        self.blocks = nn.ModuleList([
            SpatialTransformerBlock(channels, num_heads, mlp_ratio) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(channels)

    def forward(self, tokens: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
        cos, sin = self.rope(xyz)
        for block in self.blocks:
            tokens = block(tokens, cos, sin)
        return self.norm(tokens)
