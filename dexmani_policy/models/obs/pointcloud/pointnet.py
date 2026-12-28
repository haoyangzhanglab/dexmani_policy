"""Global, per-point and multi-stage PointNet features."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.models.layers import build_mlp


def build_pointnet_layers(input_channels: int, output_channels: int) -> tuple[nn.Sequential, nn.Sequential]:
    channels = [input_channels, 64, 128, 256]
    if input_channels == 6:
        channels.append(512)
    mlp = build_mlp(channels, activation=nn.ReLU, activate_last=input_channels == 3)
    projection = nn.Sequential(nn.Linear(channels[-1], output_channels), nn.LayerNorm(output_channels))
    return mlp, projection


class GlobalPointNetEncoder(nn.Module):
    """Reduce [..., points, channels] to one feature vector per frame."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.out_dim = output_channels
        self.mlp, self.output_projection = build_pointnet_layers(input_channels, output_channels)

    def forward(self, pointcloud: Tensor) -> Tensor:
        pooled = self.mlp(pointcloud).max(dim=-2).values
        return self.output_projection(pooled)


class PointNetTokenEncoder(nn.Sequential):
    """Keep a separate feature for each point used in cross-attention."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.out_dim = output_channels
        self.mlp, self.final_proj = build_pointnet_layers(input_channels, output_channels)


class MultiStagePointNetEncoder(nn.Module):
    """Fuse per-point and global features across successive PointNet stages."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.out_dim = output_channels
        hidden_channels, num_layers = 128, 4
        self.input_projection = nn.Conv1d(input_channels, hidden_channels, kernel_size=1)
        self.output_projection = nn.Conv1d(hidden_channels * num_layers, output_channels, 1)
        self.point_layers = nn.ModuleList(nn.Conv1d(hidden_channels, hidden_channels, 1) for _ in range(num_layers))
        self.global_fusion_layers = nn.ModuleList(
            nn.Conv1d(hidden_channels * 2, hidden_channels, 1) for _ in range(num_layers)
        )

    def forward(self, pointcloud: Tensor) -> Tensor:
        point_features = F.relu(self.input_projection(pointcloud.transpose(1, 2)))

        stage_features = []
        for point_layer, fusion in zip(self.point_layers, self.global_fusion_layers):
            point_features = F.relu(point_layer(point_features))
            pooled = point_features.amax(dim=-1, keepdim=True)

            # Project the global context once per cloud instead of once per point.
            point_weight, global_weight = fusion.weight.chunk(2, dim=1)
            local_features = F.conv1d(point_features, point_weight)
            global_context = F.conv1d(pooled, global_weight, fusion.bias)

            point_features = F.relu(local_features + global_context)
            stage_features.append(point_features)

        features = self.output_projection(torch.cat(stage_features, dim=1))
        return features.amax(dim=-1)
