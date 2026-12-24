"""ManiFlow experiments with per-patch state features or a separate state token."""

import torch
from torch import nn

from dexmani_policy.models.action.backbones.ditx import ConsistencyDiTX
from dexmani_policy.models.action.denoising.consistency_flow import ConsistencyFlow
from dexmani_policy.models.layers import StateEncoder
from dexmani_policy.models.obs.fusion.point_patch import PointPatchObsEncoder
from dexmani_policy.models.obs.pointcloud.transformer import ContextPointPatchTokenizer, SpatialTransformer
from dexmani_policy.policies.base import DenoisingPolicy


class ConcatPointPatchObsEncoder(nn.Module):
    """Reserve the last state_out_dim channels of each patch for its frame's robot state."""

    def __init__(
        self, pc_dim: int, state_dim: int, n_obs_steps: int, *,
        patch: dict, spatial: dict, state_key: str, state_out_dim: int,
        patch_encoder_class: type[ContextPointPatchTokenizer] = ContextPointPatchTokenizer,
    ) -> None:
        super().__init__()
        self.n_obs_steps = n_obs_steps
        self.state_key = state_key
        self.patch_encoder = patch_encoder_class(input_channels=pc_dim, **patch)
        self.spatial_encoder = SpatialTransformer(channels=self.patch_encoder.out_dim, **spatial)
        self.out_dim = self.spatial_encoder.out_dim
        if not 0 < state_out_dim < self.out_dim:
            raise ValueError(f"state_out_dim must be between 0 and token_dim={self.out_dim}, exclusive")
        self.scene_projection = nn.Linear(self.out_dim, self.out_dim - state_out_dim)
        self.state_encoder = StateEncoder(state_dim, state_out_dim)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        patches, centers = self.patch_encoder(obs["point_cloud"])
        scene = self.scene_projection(self.spatial_encoder(patches, centers))
        state = self.state_encoder(obs[self.state_key]).unsqueeze(1)
        tokens = torch.cat((scene, state.expand(-1, scene.shape[1], -1)), dim=-1)
        return tokens.unflatten(0, (-1, self.n_obs_steps)).flatten(1, 2)


class ManiFlowPatchPolicy(DenoisingPolicy):
    concat_encoder_class = ConcatPointPatchObsEncoder
    supported_action_keys = ("action", "action_ee", "action_rotvec")
    supports_rtc = True
    requires_ema_for_loss = True

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int, state_fusion: str,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        encoders = {"concat": self.concat_encoder_class, "token": PointPatchObsEncoder}
        self.obs_encoder = encoders[state_fusion](n_obs_steps=n_obs_steps, **encoder)
        action_backbone = ConsistencyDiTX(
            horizon=horizon, action_dim=action_dim, n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim, **backbone,
        )
        self.action_decoder = ConsistencyFlow(action_backbone, **decoder)
