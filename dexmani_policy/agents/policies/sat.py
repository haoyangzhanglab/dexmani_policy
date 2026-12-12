from __future__ import annotations

import torch
from torch import nn

from dexmani_policy.agents.action_decoders.backbones.sat import (
    PANDA_EEF_ALLEGRO_JOINTS,
    XARM7_XHAND_JOINTS,
    OfficialSATBackbone,
)
from dexmani_policy.agents.action_decoders.flow import RectifiedFlow
from dexmani_policy.agents.obs_encoder.pointcloud.pointnet import PointNet
from dexmani_policy.agents.obs_encoder.rgb_point import RGBPointObservationEncoder
from dexmani_policy.agents.policies.base import (
    Policy,
    module_parameter_group,
    parameter_groups,
)
from dexmani_policy.common.config import CALIBRATED_POINT_CLOUD_FIELDS


class SATObservationEncoder(nn.Module):
    """Adapt frame-major RGB-3D tokens to SAT's observation context."""

    def __init__(self, n_obs_steps, out_dim, global_scene_token, **rgb_point) -> None:
        super().__init__()
        self.encoder = RGBPointObservationEncoder(n_obs_steps=n_obs_steps, **rgb_point)
        self.projection = nn.Linear(self.encoder.out_dim, out_dim)
        self.frame_embedding = nn.Parameter(torch.zeros(1, n_obs_steps, 1, out_dim))
        self.scene_pointnet = PointNet(3, out_dim) if global_scene_token else None

    @property
    def rgb_encoder(self):
        return self.encoder.rgb_encoder

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = self.projection(self.encoder(obs))
        frames = tokens.unflatten(1, (self.encoder.n_obs_steps, -1))
        if self.scene_pointnet is not None:
            scene = self.scene_pointnet(obs["point_cloud"][..., :3])
            scene = scene.unflatten(0, (frames.shape[0], self.encoder.n_obs_steps))
            frames = torch.cat((scene.unsqueeze(2), frames), dim=2)
        return (frames + self.frame_embedding.to(tokens.dtype)).flatten(1, 2)


class SAT(Policy):
    required_identity_fields = CALIBRATED_POINT_CLOUD_FIELDS
    supported_action_keys = ("action", "action_rotvec")

    def __init__(
        self, horizon: int, n_obs_steps: int, n_action_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        joints = PANDA_EEF_ALLEGRO_JOINTS if encoder["state_key"] == "proprio" else XARM7_XHAND_JOINTS
        if (horizon, action_dim) != (16, len(joints)):
            raise ValueError("SAT requires horizon=16 and actions matching the single-arm layout")

        obs_encoder = SATObservationEncoder(n_obs_steps=n_obs_steps, out_dim=backbone["hidden_dim"], **encoder)
        model = OfficialSATBackbone(horizon=horizon, joints=joints, **backbone)
        action_decoder = RectifiedFlow(model, **decoder)
        super().__init__(
            obs_encoder, action_decoder, horizon, n_obs_steps, n_action_steps, action_dim, center_rotvec=center_rotvec,
        )

    def optimizer_groups(
        self, lr: float, obs_lr: float, weight_decay: float, obs_weight_decay: float,
    ) -> list[dict]:
        # Official SAT applies AdamW decay to the whole action backbone.
        return [
            module_parameter_group(self.action_decoder, lr=lr, weight_decay=weight_decay),
            *parameter_groups(self.obs_encoder, lr=obs_lr, weight_decay=obs_weight_decay),
        ]
