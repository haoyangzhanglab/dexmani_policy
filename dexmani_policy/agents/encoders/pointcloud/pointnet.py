"""Global, per-point and multi-stage PointNet features."""

import torch
from torch import nn
from torch.nn import functional as F

from dexmani_policy.agents.layers import StateEncoder, build_mlp

from .sampling import subsample_points


def pointnet_layers(input_channels: int, output_channels: int):
    channels = [input_channels, 64, 128, 256]
    if input_channels == 6:
        channels.append(512)
    mlp = build_mlp(channels, activation=nn.ReLU, activate_last=input_channels == 3)
    projection = nn.Sequential(nn.Linear(channels[-1], output_channels), nn.LayerNorm(output_channels))
    return mlp, projection


class GlobalPointNet(nn.Module):
    """Pool the point features into one global token before projection."""

    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.out_dim = output_channels
        self.mlp, self.output_projection = pointnet_layers(input_channels, output_channels)

    def forward(self, pointcloud: torch.Tensor) -> torch.Tensor:
        return self.output_projection(self.mlp(pointcloud).max(dim=1).values)


class DensePointNet(nn.Module):
    """ManiFlow retains one token per point for cross-attention."""

    def __init__(self, input_channels: int, out_channels: int = 128):
        super().__init__()
        self.out_dim = out_channels
        self.mlp, self.final_proj = pointnet_layers(input_channels, out_channels)

    def forward(self, pointcloud: torch.Tensor) -> torch.Tensor:
        return self.final_proj(self.mlp(pointcloud))


class MultiStagePointNet(nn.Module):
    """Fuse per-point and global features across successive PointNet stages."""

    def __init__(
        self, input_channels: int, output_channels: int,
        hidden_channels: int = 128, num_layers: int = 4,
    ):
        super().__init__()
        self.out_dim = output_channels

        self.input_projection = nn.Conv1d(input_channels, hidden_channels, kernel_size=1)
        self.activation = nn.ReLU(inplace=False)
        self.output_projection = nn.Conv1d(hidden_channels * num_layers, output_channels, 1)
        self.point_layers = nn.ModuleList(nn.Conv1d(hidden_channels, hidden_channels, 1) for _ in range(num_layers))
        self.global_fusion_layers = nn.ModuleList(
            nn.Conv1d(hidden_channels * 2, hidden_channels, 1) for _ in range(num_layers)
        )

    def forward(self, pointcloud: torch.Tensor) -> torch.Tensor:
        point_feature = self.activation(self.input_projection(pointcloud.transpose(1, 2)))

        stage_feature_list = []
        for point_layer, global_fusion_layer in zip(self.point_layers, self.global_fusion_layers):
            point_feature = self.activation(point_layer(point_feature))
            global_point_feature = point_feature.amax(dim=-1, keepdim=True)
            point_weight, global_weight = global_fusion_layer.weight.chunk(2, dim=1)
            local = F.conv1d(point_feature, point_weight)
            global_context = F.conv1d(global_point_feature, global_weight, global_fusion_layer.bias)
            point_feature = self.activation(local + global_context)
            stage_feature_list.append(point_feature)

        return self.output_projection(torch.cat(stage_feature_list, dim=1)).amax(dim=-1)


class DP3Encoder(nn.Module):
    """Global [B, T*D] condition for DP3 and the conditional action VAE."""

    def __init__(
        self, encoder_type: str, pc_dim: int, pc_out_dim: int,
        state_dim: int, state_key: str,
        num_points: int, n_obs_steps: int, state_out_dim: int, fps_random_start: bool,
    ) -> None:
        super().__init__()
        pointnet = {"dp3": GlobalPointNet, "idp3": MultiStagePointNet}[encoder_type]
        self.pc_encoder = pointnet(input_channels=pc_dim, output_channels=pc_out_dim)
        self.state_encoder = StateEncoder(state_dim, state_out_dim)
        self.state_key = state_key
        self.pc_dim = pc_dim
        self.num_points = num_points
        self.n_obs_steps = n_obs_steps
        self.fps_random_start = fps_random_start
        self.out_dim = n_obs_steps * (self.pc_encoder.out_dim + self.state_encoder.out_dim)

    def forward(self, obs: dict) -> torch.Tensor:
        pc = subsample_points(
            obs["point_cloud"][..., :self.pc_dim],
            self.num_points,
            random_start=self.training and self.fps_random_start,
        )
        features = torch.cat((self.pc_encoder(pc), self.state_encoder(obs[self.state_key])), dim=-1)
        return features.unflatten(0, (-1, self.n_obs_steps)).flatten(1)
