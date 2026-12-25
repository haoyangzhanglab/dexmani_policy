"""DP3 replaces the RGB encoder with a global point cloud and state encoder."""

import torch
from torch import nn

from dexmani_policy.models.obs.pointcloud.pointnet import GlobalPointNetEncoder, MultiStagePointNetEncoder
from dexmani_policy.models.obs.pointcloud.sampling import subsample_points
from dexmani_policy.models.obs.proprio import StateEncoder
from dexmani_policy.policies.dp import DiffusionPolicy


class PointStateObsEncoder(nn.Module):
    """Combine pooled point features and robot state into a global [B, T*D] condition."""

    def __init__(
        self,
        encoder_type: str,
        pc_dim: int,
        pc_out_dim: int,
        state_dim: int,
        state_key: str,
        num_points: int,
        n_obs_steps: int,
        state_out_dim: int,
        fps_random_start: bool,
    ) -> None:
        super().__init__()
        pointnet = {"dp3": GlobalPointNetEncoder, "idp3": MultiStagePointNetEncoder}[encoder_type]
        self.pc_encoder = pointnet(pc_dim, pc_out_dim)
        self.state_encoder = StateEncoder(state_dim, state_out_dim)
        self.state_key = state_key
        self.num_points = num_points
        self.n_obs_steps = n_obs_steps
        self.fps_random_start = fps_random_start
        self.out_dim = n_obs_steps * (self.pc_encoder.out_dim + self.state_encoder.out_dim)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        pc = subsample_points(obs["point_cloud"], self.num_points, random_start=self.training and self.fps_random_start)
        obs_features = torch.cat((self.pc_encoder(pc), self.state_encoder(obs[self.state_key])), dim=-1)
        return obs_features.unflatten(0, (-1, self.n_obs_steps)).flatten(1)


class DP3Policy(DiffusionPolicy):
    """Reuse the diffusion objective with pooled XYZ features and proprioception."""

    encoder_class = PointStateObsEncoder
