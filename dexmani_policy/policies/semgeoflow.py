"""SemGeoFlow with spatial XYZRGB patches and per-frame robot state."""

from typing import Any

import torch
from torch import nn

from dexmani_policy.models.action.backbones.ditx import ConsistencyDiTX
from dexmani_policy.models.action.denoising.consistency import ConsistencyFlow
from dexmani_policy.models.obs.pointcloud.patch import PatchTokenizer
from dexmani_policy.models.obs.pointcloud.spatial import SpatialTransformer
from dexmani_policy.models.obs.proprio import StateEncoder, fuse_frame_tokens
from dexmani_policy.policies.base import DenoisingPolicy


class SemGeoFlowEncoder(nn.Module):
    """Attend within each frame, then fuse state into [B, T*P, D] patch tokens."""

    def __init__(
        self,
        pc_dim: int,
        state_dim: int,
        n_obs_steps: int,
        *,
        state_key: str,
        state_out_dim: int,
        patch: dict[str, Any],
        appearance: dict[str, Any],
        appearance_dropout_prob: float,
        spatial: dict[str, Any],
    ) -> None:
        super().__init__()
        if pc_dim != 6:
            raise ValueError("SemGeoFlow requires pc_dim=6 (XYZRGB)")
        self.n_obs_steps = n_obs_steps
        self.state_key = state_key
        self.patch_encoder = PatchTokenizer(n_obs_steps, appearance_dropout_prob, **patch, **appearance)
        self.spatial_encoder = SpatialTransformer(channels=self.patch_encoder.out_dim, **spatial)
        self.state_encoder = StateEncoder(state_dim, state_out_dim)
        self.out_dim = self.spatial_encoder.out_dim + self.state_encoder.out_dim

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        patches, centers = self.patch_encoder(obs["point_cloud"])
        scene = self.spatial_encoder(patches, centers)
        state = self.state_encoder(obs[self.state_key])
        return fuse_frame_tokens(scene, state, self.n_obs_steps).flatten(1, 2)


class SemGeoFlowPolicy(DenoisingPolicy):
    """Learn a two-time velocity field from local geometry and color residuals."""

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
        self.obs_encoder = SemGeoFlowEncoder(n_obs_steps=n_obs_steps, **encoder)
        model = ConsistencyDiTX(
            horizon=horizon,
            action_dim=action_dim,
            n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim,
            **backbone,
        )
        self.action_decoder = ConsistencyFlow(model, **decoder)

    def teacher_inputs(self) -> dict[str, nn.Module]:
        """Reuse student observations and query only the EMA velocity field."""
        return {"ema_model": self.action_decoder.model}

    def check_point_count(self, available: int) -> None:
        self.obs_encoder.patch_encoder.check_point_count(available)
