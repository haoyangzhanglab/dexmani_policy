"""Wrist and fingertip queries with base- and wrist-frame position features."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from dexmani_policy.agents.modules import build_mlp
from dexmani_policy.common.config import positive_float, positive_int


class FourierPositionEncoding(nn.Module):
    def __init__(self, num_bands: int = 4, scale: float = 0.10) -> None:
        super().__init__()
        positive_int(num_bands, "num_bands")
        self.scale = positive_float(scale, "scale")
        self.register_buffer(
            "frequencies",
            (math.pi / self.scale) * 2.0 ** torch.arange(num_bands, dtype=torch.float32),
            persistent=False,
        )
        self.out_dim = 3 + 6 * num_bands

    def forward(self, xyz: torch.Tensor, *, scale_xyz: bool = False) -> torch.Tensor:
        coords = xyz.float()
        angles = coords.unsqueeze(-1) * self.frequencies
        features = [
            coords / self.scale if scale_xyz else coords,
            angles.sin().flatten(-2),
            angles.cos().flatten(-2),
        ]
        return torch.cat(features, dim=-1)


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

    def forward(
        self,
        eef_pose: torch.Tensor,
        fingertip_xyz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        wrist_xyz, wrist_rot6d = eef_pose.float().split((3, 6), dim=-1)
        wrist_xyz = wrist_xyz.unsqueeze(1)
        keypoints_xyz = torch.cat((wrist_xyz, fingertip_xyz.float()), dim=1)
        # Keep metric offsets in FP32 before applying the high-frequency Fourier bands.
        with torch.autocast(device_type=wrist_xyz.device.type, enabled=False):
            rotation = rotation_6d_to_matrix(wrist_rot6d)
            relative_xyz = (keypoints_xyz - wrist_xyz) @ rotation

        positions = torch.stack((keypoints_xyz, relative_xyz), dim=-2)
        position_features = self.position_encoding(positions).flatten(-2)
        orientation = self.orientation_encoder(wrist_rot6d).unsqueeze(1).expand(-1, self.num_queries, -1)
        finger_features = self.finger_embedding.weight.expand(eef_pose.shape[0], -1, -1)

        queries = self.query_encoder(torch.cat((position_features, orientation, finger_features), dim=-1))
        return queries, keypoints_xyz, rotation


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
        self.gate = build_mlp([2 * channels, gate_hidden, 1], normalize=False)
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale)))

    def forward(self, hand_queries: torch.Tensor, fingertip_force: torch.Tensor) -> torch.Tensor:
        if fingertip_force.shape != (hand_queries.shape[0], 5, 3):
            raise ValueError(
                f"finger_tactile_force must have shape [B,5,3], got {tuple(fingertip_force.shape)}"
            )

        force = fingertip_force.float() / self.force_scale
        force_tokens = self.force_encoder(force.to(self.force_encoder[0].weight.dtype))
        finger_embedding = self.finger_embedding.weight.to(force_tokens.dtype)
        wrist, fingers = hand_queries.split((1, 5), dim=1)
        gate_input = torch.cat((fingers.to(force_tokens.dtype), force_tokens + finger_embedding), dim=-1)
        gate = torch.sigmoid(self.gate(gate_input)).to(fingers.dtype)
        force_delta = self.force_projection(force_tokens).to(hand_queries.dtype)
        updated_fingers = torch.addcmul(fingers, gate * self.residual_scale.to(fingers.dtype), force_delta)
        return torch.cat((wrist, updated_fingers), dim=1)
