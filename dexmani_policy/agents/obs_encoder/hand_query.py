"""Kinematics-anchored hand queries with lightweight tactile and 3D geometry conditioning."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from dexmani_policy.agents.modules import build_mlp
from dexmani_policy.agents.obs_encoder.pointcloud.ops import preprocess_point_cloud
from dexmani_policy.agents.obs_encoder.pointcloud.point_transformer import PointTransformerEncoder


class FourierPositionEncoding(nn.Module):
    def __init__(self, num_bands: int = 4, scale: float = 0.10) -> None:
        super().__init__()
        if type(num_bands) is not int or num_bands <= 0:
            raise ValueError("num_bands must be a positive integer")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be finite and positive")
        self.num_bands = num_bands
        self.scale = float(scale)
        self.register_buffer(
            "frequencies",
            2.0 ** torch.arange(num_bands, dtype=torch.float32),
            persistent=False,
        )
        self.out_dim = 3 + 6 * num_bands

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        xyz = xyz.float()
        angles = (
            xyz.unsqueeze(-1)
            * self.frequencies.to(device=xyz.device)
            * (math.pi / self.scale)
        )
        return torch.cat(
            (xyz, angles.sin().flatten(-2), angles.cos().flatten(-2)),
            dim=-1,
        )


def rotation_6d_to_matrix(rotation_6d: torch.Tensor) -> torch.Tensor:
    """Recover a rotation matrix from its first two columns."""
    first = F.normalize(rotation_6d[..., :3], dim=-1, eps=1e-6)
    second_raw = rotation_6d[..., 3:6]
    second_raw = second_raw - (first * second_raw).sum(dim=-1, keepdim=True) * first
    second = F.normalize(second_raw, dim=-1, eps=1e-6)
    third = torch.cross(first, second, dim=-1)
    return torch.stack((first, second, third), dim=-1)


class HandKinematicQueryEncoder(nn.Module):
    """Encode wrist + five fingertips while retaining base- and wrist-frame geometry."""

    num_queries = 6

    def __init__(
        self,
        channels: int,
        position_num_bands: int = 4,
        position_scale: float = 0.10,
    ) -> None:
        super().__init__()
        self.position_encoding = FourierPositionEncoding(position_num_bands, position_scale)
        self.orientation_encoder = build_mlp([6, channels, channels], activate_last=True)
        self.finger_embedding = nn.Embedding(self.num_queries, channels)
        input_dim = 2 * self.position_encoding.out_dim + 2 * channels
        self.query_encoder = build_mlp([input_dim, channels, channels], activate_last=True)
        self.out_dim = channels

    def forward(
        self,
        eef_pose: torch.Tensor,
        fingertip_xyz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if eef_pose.ndim != 2 or eef_pose.shape[-1] != 9:
            raise ValueError(f"eef_pose must have shape [B,9], got {tuple(eef_pose.shape)}")
        if fingertip_xyz.shape != (eef_pose.shape[0], 5, 3):
            raise ValueError(
                f"fingertip_xyz must have shape [B,5,3], got {tuple(fingertip_xyz.shape)}"
            )

        wrist_xyz = eef_pose[:, :3].float()
        wrist_rot6d = eef_pose[:, 3:9].float()
        fingertips = fingertip_xyz.float()
        rotation = rotation_6d_to_matrix(wrist_rot6d)

        # Row-vector form of R^T (p_finger - p_wrist).
        relative_fingertips = torch.matmul(fingertips - wrist_xyz.unsqueeze(1), rotation)
        keypoints_xyz = torch.cat((wrist_xyz.unsqueeze(1), fingertips), dim=1)
        relative_xyz = torch.cat(
            (torch.zeros_like(wrist_xyz).unsqueeze(1), relative_fingertips),
            dim=1,
        )

        absolute_features = self.position_encoding(keypoints_xyz)
        relative_features = self.position_encoding(relative_xyz)
        orientation = self.orientation_encoder(wrist_rot6d).unsqueeze(1).expand(-1, self.num_queries, -1)
        finger_ids = torch.arange(self.num_queries, device=eef_pose.device)
        finger_features = self.finger_embedding(finger_ids).unsqueeze(0).expand(eef_pose.shape[0], -1, -1)

        queries = self.query_encoder(
            torch.cat(
                (absolute_features, relative_features, orientation, finger_features),
                dim=-1,
            )
        )
        return queries, keypoints_xyz


class PerFingerForceGate(nn.Module):
    """Use local 3D fingertip force as a small residual condition on its matching query."""

    def __init__(
        self,
        channels: int,
        hidden_dim: int = 64,
        force_scale: Sequence[float] = (1.0, 1.0, 1.0),
        residual_scale: float = 0.1,
    ) -> None:
        super().__init__()
        scale = torch.as_tensor(tuple(force_scale), dtype=torch.float32)
        if scale.shape != (3,) or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("force_scale must contain three finite positive values")
        if not math.isfinite(residual_scale) or residual_scale < 0:
            raise ValueError("residual_scale must be finite and nonnegative")
        self.register_buffer("force_scale", scale, persistent=False)
        self.force_encoder = nn.Sequential(
            nn.Linear(3, hidden_dim, bias=False),
            nn.GELU(),
            nn.Linear(hidden_dim, channels, bias=False),
        )
        self.force_projection = nn.Linear(channels, channels, bias=False)
        self.finger_embedding = nn.Embedding(5, channels)
        gate_hidden = max(channels // 2, 16)
        self.gate = nn.Sequential(
            nn.Linear(2 * channels, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1),
        )
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale)))

    def forward(self, hand_queries: torch.Tensor, fingertip_force: torch.Tensor) -> torch.Tensor:
        if fingertip_force.shape != (hand_queries.shape[0], 5, 3):
            raise ValueError(
                f"finger_tactile_force must have shape [B,5,3], got {tuple(fingertip_force.shape)}"
            )

        force = fingertip_force.float() / self.force_scale.to(fingertip_force.device)
        force_tokens = self.force_encoder(force.to(self.force_encoder[0].weight.dtype))
        finger_ids = self.finger_embedding.weight.to(force_tokens.dtype).unsqueeze(0)
        gate_input = torch.cat(
            (hand_queries[:, 1:].to(force_tokens.dtype), force_tokens + finger_ids),
            dim=-1,
        )
        gate = torch.sigmoid(self.gate(gate_input))
        force_delta = self.force_projection(force_tokens).to(hand_queries.dtype)
        updated_fingers = (
            hand_queries[:, 1:]
            + self.residual_scale.to(hand_queries.dtype) * gate.to(hand_queries.dtype) * force_delta
        )
        # The wrist query has no corresponding fingertip sensor and remains unchanged.
        return torch.cat((hand_queries[:, :1], updated_fingers), dim=1)


class GeometryAwareCrossAttention(nn.Module):
    """Hand queries retrieve point features with a learned relative-3D attention bias."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        num_scene_features: int,
        geometry_num_bands: int = 4,
        geometry_scale: float = 0.10,
        geometry_hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        if channels % num_heads:
            raise ValueError("channels must be divisible by num_heads")
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.num_scene_features = num_scene_features

        fused_dim = channels * num_scene_features
        self.scene_feature_fusion = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, channels),
            nn.GELU(),
            nn.LayerNorm(channels),
        )
        self.query_norm = nn.LayerNorm(channels)
        self.key_norm = nn.LayerNorm(channels)
        self.query_projection = nn.Linear(channels, channels, bias=False)
        self.key_projection = nn.Linear(channels, channels, bias=False)
        self.value_projection = nn.Linear(channels, channels, bias=False)
        self.output_projection = nn.Linear(channels, channels)

        self.geometry_encoding = FourierPositionEncoding(geometry_num_bands, geometry_scale)
        self.geometry_bias = nn.Sequential(
            nn.Linear(self.geometry_encoding.out_dim + 1, geometry_hidden_dim),
            nn.GELU(),
            nn.Linear(geometry_hidden_dim, num_heads),
        )
        # Start from ordinary cross-attention and let training learn the useful metric bias.
        nn.init.zeros_(self.geometry_bias[-1].weight)
        nn.init.zeros_(self.geometry_bias[-1].bias)

        self.output_norm = nn.LayerNorm(channels)
        self.ffn_norm = nn.LayerNorm(channels)
        self.ffn = build_mlp([channels, 2 * channels, channels], normalize=False)

    def forward(
        self,
        hand_queries: torch.Tensor,
        hand_xyz: torch.Tensor,
        scene_features: Sequence[torch.Tensor],
        scene_xyz: torch.Tensor,
    ) -> torch.Tensor:
        if len(scene_features) != self.num_scene_features:
            raise ValueError(
                f"Expected {self.num_scene_features} scene feature levels, got {len(scene_features)}"
            )
        scene_tokens = self.scene_feature_fusion(torch.cat(tuple(scene_features), dim=-1))
        batch, num_queries, _ = hand_queries.shape
        num_scene_points = scene_tokens.shape[1]

        query = self.query_projection(self.query_norm(hand_queries))
        key = self.key_projection(self.key_norm(scene_tokens))
        value = self.value_projection(scene_tokens)
        query = query.reshape(batch, num_queries, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.reshape(batch, num_scene_points, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.reshape(batch, num_scene_points, self.num_heads, self.head_dim).transpose(1, 2)

        relative_xyz = scene_xyz.unsqueeze(1) - hand_xyz.unsqueeze(2)
        relative_features = self.geometry_encoding(relative_xyz)
        relative_distance = relative_xyz.norm(dim=-1, keepdim=True) / self.geometry_encoding.scale
        geometry_input = torch.cat((relative_features, relative_distance), dim=-1)
        attention_bias = self.geometry_bias(geometry_input).permute(0, 3, 1, 2)
        update = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_bias.to(query.dtype),
        )
        update = update.transpose(1, 2).reshape(batch, num_queries, self.channels)

        hand_queries = self.output_norm(hand_queries + self.output_projection(update))
        return hand_queries + self.ffn(self.ffn_norm(hand_queries))


class GeometryAwareHandQueryObservationEncoder(nn.Module):
    """Point-cloud K/V queried by six tactile-conditioned, spatially anchored hand tokens."""

    def __init__(
        self,
        pc_dim: int = 3,
        num_points: int = 1024,
        n_obs_steps: int = 2,
        pc_encoder_config: dict | None = None,
        fps_random_config: dict | None = None,
        hand_position_num_bands: int = 4,
        hand_position_scale: float = 0.10,
        tactile_hidden_dim: int = 64,
        tactile_force_scale: Sequence[float] = (1.0, 1.0, 1.0),
        tactile_residual_scale: float = 0.1,
        geometry_num_heads: int = 8,
        geometry_num_bands: int = 4,
        geometry_scale: float = 0.10,
        geometry_hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        if pc_dim not in (3, 6):
            raise ValueError("pc_dim must be 3 (XYZ) or 6 (XYZRGB)")
        if type(num_points) is not int or num_points <= 0:
            raise ValueError("num_points must be a positive integer")
        if type(n_obs_steps) is not int or n_obs_steps <= 0:
            raise ValueError("n_obs_steps must be a positive integer")

        self.pc_dim = pc_dim
        self.num_points = num_points
        self.n_obs_steps = n_obs_steps
        fps_config = {
            "use_random": True,
            "use_random_start": True,
            "use_shuffle_output": False,
            **(fps_random_config or {}),
        }
        self.scene_encoder = PointTransformerEncoder(
            input_channels=pc_dim,
            fps_random_config=fps_config,
            **(pc_encoder_config or {}),
        )
        channels = self.scene_encoder.out_dim
        num_scene_features = len(self.scene_encoder.spatial_encoder.blocks) + 1

        self.hand_encoder = HandKinematicQueryEncoder(
            channels,
            position_num_bands=hand_position_num_bands,
            position_scale=hand_position_scale,
        )
        self.tactile_gate = PerFingerForceGate(
            channels,
            hidden_dim=tactile_hidden_dim,
            force_scale=tactile_force_scale,
            residual_scale=tactile_residual_scale,
        )
        self.geometry_attention = GeometryAwareCrossAttention(
            channels,
            num_heads=geometry_num_heads,
            num_scene_features=num_scene_features,
            geometry_num_bands=geometry_num_bands,
            geometry_scale=geometry_scale,
            geometry_hidden_dim=geometry_hidden_dim,
        )
        self.out_dim = channels

    @property
    def effective_config(self) -> dict:
        return {
            "pc_dim": self.pc_dim,
            "num_points": self.num_points,
            "n_obs_steps": self.n_obs_steps,
            "pc_encoder_config": self.scene_encoder.effective_config,
            "fps_random_config": self.scene_encoder.fps_random_config,
            "hand_position_num_bands": self.hand_encoder.position_encoding.num_bands,
            "hand_position_scale": self.hand_encoder.position_encoding.scale,
            "tactile_hidden_dim": self.tactile_gate.force_encoder[0].out_features,
            "tactile_force_scale": self.tactile_gate.force_scale.tolist(),
            "tactile_residual_scale": float(self.tactile_gate.residual_scale.detach()),
            "geometry_num_heads": self.geometry_attention.num_heads,
            "geometry_num_bands": self.geometry_attention.geometry_encoding.num_bands,
            "geometry_scale": self.geometry_attention.geometry_encoding.scale,
            "geometry_hidden_dim": self.geometry_attention.geometry_bias[0].out_features,
        }

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        points = preprocess_point_cloud(
            obs["point_cloud"],
            self.num_points,
            self.scene_encoder.fps_random_config,
            training=self.training,
        )
        scene = self.scene_encoder.forward_features(points)
        hand_queries, hand_xyz = self.hand_encoder(obs["eef_pose"], obs["fingertip_xyz"])
        hand_queries = self.tactile_gate(hand_queries, obs["finger_tactile_force"])
        fused = self.geometry_attention(
            hand_queries,
            hand_xyz,
            scene["features"],
            scene["xyz"],
        )
        if fused.shape[0] % self.n_obs_steps:
            raise ValueError(
                f"Flattened observation batch {fused.shape[0]} is not divisible by n_obs_steps={self.n_obs_steps}"
            )
        return fused.unflatten(0, (-1, self.n_obs_steps)).flatten(1, 2)
