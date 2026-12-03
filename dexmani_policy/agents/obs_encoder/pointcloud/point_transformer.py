"""Lightweight, spatially anchored 3D tokens from points in a common metric frame."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from dexmani_policy.agents.modules import build_mlp
from dexmani_policy.common.config import positive_float

from .ops import index_points, sample_point_patches
from .rope import RotaryPositionEmbedding3D


class LocalGeometryEmbedding(nn.Module):
    """R3D-style PointNet patch context fusion with lightweight point-wise MLPs."""

    def __init__(
        self, input_channels: int, channels: int, geometry_scale: float,
        local_hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        self.geometry_scale = positive_float(geometry_scale, "geometry_scale")
        self.point_mlp = build_mlp(
            [input_channels, local_hidden_dim, local_hidden_dim], activate_last=True,
        )
        self.point_projection = nn.Linear(local_hidden_dim, local_hidden_dim, bias=False)
        self.context_projection = nn.Linear(local_hidden_dim, local_hidden_dim)
        # The two projections form a single affine map with fan-in 2C.
        bound = (2 * local_hidden_dim) ** -0.5
        for parameter in (self.point_projection.weight, self.context_projection.weight, self.context_projection.bias):
            nn.init.uniform_(parameter, -bound, bound)
        self.context_mlp = nn.Sequential(
            nn.LayerNorm(local_hidden_dim), nn.GELU(), nn.Linear(local_hidden_dim, local_hidden_dim),
        )
        self.projection = nn.Linear(local_hidden_dim, channels)

    def forward(
        self, points: torch.Tensor, centers: torch.Tensor, neighbors: torch.Tensor,
    ) -> torch.Tensor:
        grouped_points = index_points(points, neighbors)
        grouped_points[..., :3].sub_(centers.unsqueeze(2)).div_(self.geometry_scale)
        features = self.point_mlp(grouped_points.to(self.point_mlp[0].weight.dtype))
        context = features.amax(dim=2, keepdim=True)
        features = self.point_projection(features) + self.context_projection(context)
        features = self.context_mlp(features)
        return self.projection(features.amax(dim=2))


class LocalPatchEncoder(nn.Module):
    """Encode local geometry and absolute position at FPS patch centers."""

    def __init__(
        self,
        input_channels: int = 6,
        channels: int = 192,
        num_patches: int = 128,
        group_size: int = 32,
        geometry_scale: float = 0.10,
        fps_random_config: dict | None = None,
        local_hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        self.effective_config = dict(
            channels=channels, num_patches=num_patches, group_size=group_size,
            geometry_scale=geometry_scale, local_hidden_dim=local_hidden_dim,
        )
        if input_channels not in (3, 6):
            raise ValueError("input_channels must be 3 (XYZ) or 6 (XYZRGB)")
        sizes = (channels, num_patches, group_size, local_hidden_dim)
        if any(type(value) is not int or value <= 0 for value in sizes):
            raise ValueError("sizes must be positive integers")

        self.input_channels = input_channels
        self.out_dim = channels
        self.num_patches = num_patches
        self.group_size = group_size
        self.fps_random_config = dict(fps_random_config or {})

        self.geometry_embedding = LocalGeometryEmbedding(
            input_channels, channels, geometry_scale, local_hidden_dim,
        )
        self.position_embedding = build_mlp([3, 128, channels], normalize=False)

    def forward(self, pointcloud: torch.Tensor) -> dict[str, torch.Tensor]:
        if pointcloud.ndim != 3:
            raise ValueError(f"Expected point cloud [B,N,C], got {tuple(pointcloud.shape)}")
        batch_size, _, channels = pointcloud.shape
        if batch_size == 0 or channels < self.input_channels:
            raise ValueError(
                f"Invalid point cloud shape {tuple(pointcloud.shape)}: require B > 0, "
                f"C >= {self.input_channels}"
            )
        points = pointcloud[..., : self.input_channels].float().contiguous()
        xyz = points[..., :3].contiguous()
        with torch.autocast(device_type=pointcloud.device.type, enabled=False):
            centers, neighbors = sample_point_patches(
                xyz,
                self.num_patches,
                self.group_size,
                self.fps_random_config,
                self.training,
            )

        tokens = self.geometry_embedding(points, centers, neighbors)
        # Preserve absolute metric position alongside relative geometry.
        position = self.position_embedding(centers.to(self.position_embedding[0].weight.dtype))
        tokens = tokens + position.to(tokens.dtype)
        return {"tokens": tokens, "xyz": centers, "neighbor_idx": neighbors}


class SpatialTransformerBlock(nn.Module):
    """Global Pre-LN attention with Q/K normalization before 3D RoPE."""

    def __init__(self, channels: int, num_heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm1 = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.projection = nn.Linear(channels, channels)
        self.norm2 = nn.LayerNorm(channels)
        hidden = int(channels * mlp_ratio)
        self.ffn = build_mlp([channels, hidden, channels], normalize=False)
        self.attention_gain = nn.Parameter(torch.full((channels,), 0.1))
        self.ffn_gain = nn.Parameter(torch.full((channels,), 0.1))

    def forward(self, tokens: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, m, d = tokens.shape
        qkv = self.qkv(self.norm1(tokens)).reshape(b, m, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = RotaryPositionEmbedding3D.apply_rotary(self.q_norm(q), cos, sin)
        k = RotaryPositionEmbedding3D.apply_rotary(self.k_norm(k), cos, sin)
        update = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        update = update.transpose(1, 2).reshape(b, m, d)

        tokens = tokens + self.attention_gain.to(tokens.dtype) * self.projection(update)
        return tokens + self.ffn_gain.to(tokens.dtype) * self.ffn(self.norm2(tokens))


class SpatialContextEncoder(nn.Module):
    """Contextualize spatial tokens using metric 3D RoPE."""

    def __init__(
        self, channels: int = 192, depth: int = 2, num_heads: int = 8,
        mlp_ratio: float = 2.0, rope_scale: float = 0.05, rope_base: float = 100.0,
    ) -> None:
        super().__init__()
        self.effective_config = dict(
            channels=channels, depth=depth, num_heads=num_heads,
            mlp_ratio=mlp_ratio, rope_scale=rope_scale, rope_base=rope_base,
        )
        if any(type(value) is not int or value <= 0 for value in (channels, depth, num_heads)):
            raise ValueError("sizes must be positive integers")
        if channels % num_heads:
            raise ValueError("channels must be divisible by num_heads")
        if int(channels * mlp_ratio) < 1:
            raise ValueError("mlp_ratio must produce a positive hidden dimension")
        self.out_dim = channels
        self.rope = RotaryPositionEmbedding3D(channels // num_heads, rope_scale, rope_base)
        self.blocks = nn.ModuleList([
            SpatialTransformerBlock(channels, num_heads, mlp_ratio) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(channels)

    def forward_features(
        self, tokens: torch.Tensor, xyz: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        cos, sin = self.rope(xyz)
        features = []
        for block in self.blocks:
            tokens = block(tokens, cos, sin)
            features.append(self.norm(tokens))
        return features[-1], tuple(features)

    def forward(self, tokens: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
        cos, sin = self.rope(xyz)
        for block in self.blocks:
            tokens = block(tokens, cos, sin)
        return self.norm(tokens)


class PointTransformerEncoder(nn.Module):
    """Encode finite, unpadded metric point clouds into dense spatial tokens."""

    def __init__(
        self,
        input_channels: int = 6,
        channels: int = 192,
        num_patches: int = 128,
        group_size: int = 32,
        depth: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        geometry_scale: float = 0.10,
        rope_scale: float = 0.05,
        rope_base: float = 100.0,
        fps_random_config: dict | None = None,
        local_hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        self.patch_encoder = LocalPatchEncoder(
            input_channels=input_channels, channels=channels, num_patches=num_patches,
            group_size=group_size, geometry_scale=geometry_scale,
            fps_random_config=fps_random_config, local_hidden_dim=local_hidden_dim,
        )
        self.spatial_encoder = SpatialContextEncoder(
            channels=channels, depth=depth, num_heads=num_heads,
            mlp_ratio=mlp_ratio, rope_scale=rope_scale, rope_base=rope_base,
        )
        self.out_dim = self.spatial_encoder.out_dim

    @property
    def effective_config(self) -> dict:
        return {**self.patch_encoder.effective_config, **self.spatial_encoder.effective_config}

    @property
    def fps_random_config(self) -> dict:
        return self.patch_encoder.fps_random_config

    def forward_features(self, pointcloud: torch.Tensor) -> dict[str, torch.Tensor | tuple[torch.Tensor, ...]]:
        patches = self.patch_encoder(pointcloud)
        tokens, layer_features = self.spatial_encoder.forward_features(
            patches["tokens"], patches["xyz"],
        )
        patch_features = self.spatial_encoder.norm(patches["tokens"])
        return {
            "tokens": tokens,
            "xyz": patches["xyz"],
            "features": (patch_features, *layer_features),
            "neighbor_idx": patches["neighbor_idx"],
        }

    def forward(self, pointcloud: torch.Tensor) -> torch.Tensor:
        patches = self.patch_encoder(pointcloud)
        return self.spatial_encoder(patches["tokens"], patches["xyz"])
