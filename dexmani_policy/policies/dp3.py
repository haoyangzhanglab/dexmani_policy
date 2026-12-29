"""DP3 with pooled point clouds and proprioceptive history."""

from typing import Any

import torch
from einops import rearrange
from torch import Tensor, nn

from dexmani_policy.models.action.backbones.unet1d import ConditionalUnet1D
from dexmani_policy.models.action.denoising.diffusion import DiffusionDecoder
from dexmani_policy.models.obs.pointcloud.pointnet import GlobalPointNetEncoder, MultiStagePointNetEncoder
from dexmani_policy.models.obs.pointcloud.sampling import subsample_points
from dexmani_policy.models.obs.proprio import StateEncoder
from dexmani_policy.policies.base import DenoisingPolicy


class PointStateEncoder(nn.Module):
    """Pool each point cloud and concatenate the state history into one U-Net condition."""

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
        state_dropout_prob: float,
        fps_random_start: bool,
    ) -> None:
        super().__init__()
        pointnet_cls = {"dp3": GlobalPointNetEncoder, "idp3": MultiStagePointNetEncoder}[encoder_type]
        self.pc_encoder = pointnet_cls(pc_dim, pc_out_dim)
        self.state_encoder = StateEncoder(state_dim, state_out_dim, n_obs_steps, state_dropout_prob)

        self.state_key = state_key
        self.num_points = num_points
        self.n_obs_steps = n_obs_steps
        self.fps_random_start = fps_random_start
        self.out_dim = n_obs_steps * (self.pc_encoder.out_dim + self.state_encoder.out_dim)

    def forward(self, obs: dict[str, Tensor]) -> Tensor:
        points = subsample_points(
            obs["point_cloud"], self.num_points, random_start=self.training and self.fps_random_start
        )
        scene_features = self.pc_encoder(points)
        state_features = self.state_encoder(obs[self.state_key])
        frame_features = torch.cat((scene_features, state_features), dim=-1)
        return rearrange(frame_features, "(b t) d -> b (t d)", t=self.n_obs_steps)


class DP3Policy(DenoisingPolicy):
    """Condition action diffusion on pooled XYZ or XYZRGB features and proprioception."""

    supported_action_keys = ("action", "action_ee", "action_rotvec")
    supports_rtc = True

    def __init__(
        self,
        horizon: int,
        n_obs_steps: int,
        action_dim: int,
        encoder: dict[str, Any],
        backbone: dict[str, Any],
        decoder: dict[str, Any],
        center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)

        self.obs_encoder = PointStateEncoder(n_obs_steps=n_obs_steps, **encoder)

        model = ConditionalUnet1D(
            horizon=horizon, input_dim=action_dim, context_dim=self.obs_encoder.out_dim, **backbone
        )
        self.action_decoder = DiffusionDecoder(model, **decoder)
