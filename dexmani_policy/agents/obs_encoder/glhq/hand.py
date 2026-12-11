"""Wrist and fingertip queries with base- and wrist-frame position features."""

from __future__ import annotations

import math

import torch
from torch import nn

from dexmani_policy.agents.modules import build_mlp
from dexmani_policy.agents.obs_encoder.hand_query import rotation_6d_to_matrix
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
