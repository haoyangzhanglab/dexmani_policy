"""ManiFlow V2 geometry with a zero-initialized, patch-aligned RGB residual."""

import torch
from torch import nn

from dexmani_policy.models.action.backbones.ditx import ConsistencyDiTX
from dexmani_policy.models.action.denoising.consistency_flow import ConsistencyFlow
from dexmani_policy.models.layers import StateEncoder, build_mlp
from dexmani_policy.models.obs.pointcloud.sampling import gather_points
from dexmani_policy.models.obs.pointcloud.transformer import (
    PointPatchTokenizer,
    SpatialTransformer,
    sample_point_patches,
)
from dexmani_policy.policies.base import DenoisingPolicy


class RGBResidualPatchTokenizer(PointPatchTokenizer):
    """Use one XYZ neighborhood for both the V2 geometry and the point colors."""

    def __init__(
        self, patch: dict, n_obs_steps: int, appearance_dropout_prob: float, *,
        rgb_input_dim: int, rgb_hidden_dim: int, rgb_feature_dim: int, rgb_dim: int,
    ) -> None:
        super().__init__(input_channels=3, **patch)
        if rgb_input_dim != 6 or rgb_dim != self.out_dim:
            raise ValueError(f"RGB and RGB deviations require rgb_input_dim=6 and residual width rgb_dim={self.out_dim}")
        if not 0 <= appearance_dropout_prob <= 1:
            raise ValueError("appearance_dropout_prob must be in [0, 1]")
        self.n_obs_steps = n_obs_steps
        self.appearance_dropout_prob = appearance_dropout_prob
        self.rgb_mlp = build_mlp([rgb_input_dim, rgb_hidden_dim, rgb_feature_dim], activate_last=True)
        self.rgb_projection = nn.Linear(2 * rgb_feature_dim, rgb_dim)
        nn.init.zeros_(self.rgb_projection.weight)
        nn.init.zeros_(self.rgb_projection.bias)

    def forward(self, pointcloud: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if pointcloud.ndim != 3 or pointcloud.shape[-1] != 6:
            raise ValueError(f"ManiFlow V8 requires XYZRGB point_cloud [BT, N, 6], got {tuple(pointcloud.shape)}")
        points, centers, neighbors = sample_point_patches(
            pointcloud, self.num_points, self.num_patches, self.group_size,
            random_start=self.training and self.fps_random_start,
        )
        local = self.geometry_embedding(points[..., :3], centers, neighbors)
        geometry = local + self.position_embedding(centers)

        # Dense kNN rejects K > N, so all K entries are valid in both branches.
        rgb = gather_points(points[..., 3:], neighbors)
        deviations = rgb - rgb.mean(dim=2, keepdim=True)
        features = self.rgb_mlp(torch.cat((rgb, deviations), dim=-1))
        pooled = torch.cat((features.mean(dim=2), features.amax(dim=2)), dim=-1)
        residual = self.rgb_projection(pooled)
        if self.training and self.appearance_dropout_prob:
            # One decision per observation window, shared across frames, patches and channels.
            residual = residual.unflatten(0, (-1, self.n_obs_steps))
            keep = torch.rand((residual.shape[0], 1, 1, 1), device=residual.device) >= self.appearance_dropout_prob
            residual = (residual * keep).flatten(0, 1)
        return geometry + residual, centers


class ManiFlowV8ObsEncoder(nn.Module):
    """Append each frame's state after spatial attention, preserving V2 frame order."""

    def __init__(
        self, pc_dim: int, state_dim: int, n_obs_steps: int, *, state_key: str, state_out_dim: int,
        token_dim: int, patch: dict, appearance: dict, appearance_dropout_prob: float, spatial: dict,
    ) -> None:
        super().__init__()
        if pc_dim != 6:
            raise ValueError("ManiFlow V8 requires pc_dim=6 (XYZRGB)")
        self.n_obs_steps = n_obs_steps
        self.state_key = state_key
        self.patch_encoder = RGBResidualPatchTokenizer(patch, n_obs_steps, appearance_dropout_prob, **appearance)
        self.spatial_encoder = SpatialTransformer(channels=self.patch_encoder.out_dim, **spatial)
        self.state_encoder = StateEncoder(state_dim, state_out_dim)
        if token_dim != self.spatial_encoder.out_dim + self.state_encoder.out_dim:
            raise ValueError("token_dim must equal the sum of patch.channels and state_out_dim")
        self.out_dim = token_dim

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        patches, centers = self.patch_encoder(obs["point_cloud"])
        scene = self.spatial_encoder(patches, centers)
        state = self.state_encoder(obs[self.state_key]).unsqueeze(1)
        tokens = torch.cat((scene, state.expand(-1, scene.shape[1], -1)), dim=-1)
        return tokens.unflatten(0, (-1, self.n_obs_steps)).flatten(1, 2)


class ManiFlowV8Policy(DenoisingPolicy):
    supported_action_keys = ("action", "action_ee", "action_rotvec")
    supports_rtc = True
    requires_ema_for_loss = True

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        self.obs_encoder = ManiFlowV8ObsEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_backbone = ConsistencyDiTX(
            horizon=horizon, action_dim=action_dim, n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim, **backbone,
        )
        self.action_decoder = ConsistencyFlow(action_backbone, **decoder)
