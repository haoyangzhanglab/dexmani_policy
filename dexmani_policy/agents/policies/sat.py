from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from dexmani_policy.agents.action_decoders.backbones.sat import (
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


class SATObservationEncoder(nn.Module):
    """Adapt frame-major RGB-3D tokens to SAT's observation context."""

    def __init__(self, encoder: RGBPointObservationEncoder, out_dim: int, global_scene_token: bool = False) -> None:
        super().__init__()
        self.encoder = encoder
        self.projection = nn.Linear(encoder.out_dim, out_dim)
        self.frame_embedding = nn.Parameter(torch.zeros(1, encoder.n_obs_steps, 1, out_dim))
        self.scene_pointnet = PointNet(3, out_dim, pooling="max") if global_scene_token else None

    @property
    def rgb_encoder(self):
        return self.encoder.rgb_encoder

    @property
    def effective_config(self) -> dict:
        return self.encoder.effective_config

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = self.projection(self.encoder(obs))
        frames = tokens.unflatten(1, (self.encoder.n_obs_steps, -1))
        if self.scene_pointnet is not None:
            scene = self.scene_pointnet(obs["point_cloud"][..., :3])
            scene = scene.unflatten(0, (frames.shape[0], self.encoder.n_obs_steps))
            frames = torch.cat((scene.unsqueeze(2), frames), dim=2)
        return (frames + self.frame_embedding.to(tokens.dtype)).flatten(1, 2)


class SAT(Policy):
    required_identity_fields = frozenset({"point_cloud", "camera_intrinsic", "camera_extrinsic"})
    supported_action_keys = ("action",)

    def __init__(
        self,
        horizon: int = 16,
        n_obs_steps: int = 2,
        n_action_steps: int = 8,
        action_dim: int = 19,
        pc_dim: int = 3,
        state_dim: int = 19,
        num_points: int = 1024,
        pc_encoder_config: dict | None = None,
        fps_random_config: dict | None = None,
        rgb_backbone_config: dict | None = None,
        rgb_backbone_name: Literal["dino", "dinov3", "siglip"] = "dino",
        rgb_semantic_sampling: Literal["center", "group_mean"] = "center",
        hidden_dim: int = 256,
        depth: int = 8,
        num_heads: int = 8,
        dim_head: int = 64,
        mlp_ratio: float = 4.0,
        softclamp_value: float = 50.0,
        fm_sigma: float = 0.0,
        num_inference_steps: int = 10,
        time_sample_mode: str = "uniform",
        action_repeat: int = 1,
        inference_init: str = "zeros",
        training_shuffle: bool = True,
        global_scene_token: bool = False,
    ) -> None:
        if (horizon, action_dim) != (16, len(XARM7_XHAND_JOINTS)):
            raise ValueError("SAT requires horizon=16 and xArm7 + XHand12 actions")
        if fm_sigma != 0.0:
            raise ValueError("SAT uses RectifiedFlow with fm_sigma=0.0")

        rgb_point = RGBPointObservationEncoder(
            pc_dim=pc_dim,
            state_dim=state_dim,
            num_points=num_points,
            n_obs_steps=n_obs_steps,
            pc_encoder_config=pc_encoder_config,
            fps_random_config=fps_random_config,
            rgb_backbone_config=rgb_backbone_config,
            rgb_backbone_name=rgb_backbone_name,
            rgb_semantic_sampling=rgb_semantic_sampling,
        )
        obs_encoder = SATObservationEncoder(rgb_point, out_dim=hidden_dim, global_scene_token=global_scene_token)

        backbone = OfficialSATBackbone(
            horizon=horizon,
            hidden_dim=hidden_dim,
            depth=depth,
            num_heads=num_heads,
            dim_head=dim_head,
            mlp_ratio=mlp_ratio,
            softclamp_value=softclamp_value,
        )

        action_decoder = RectifiedFlow(
            model=backbone,
            num_inference_steps=num_inference_steps,
            action_repeat=action_repeat,
            time_sample_mode=time_sample_mode,
            inference_init=inference_init,
            training_shuffle=training_shuffle,
        )

        super().__init__(
            obs_encoder=obs_encoder,
            action_decoder=action_decoder,
            horizon=horizon,
            n_obs_steps=n_obs_steps,
            n_action_steps=n_action_steps,
            action_dim=action_dim,
        )

    def optimizer_groups(
        self, lr: float, obs_lr: float, weight_decay: float, obs_weight_decay: float,
    ) -> list[dict]:
        # Official SAT applies AdamW decay to the whole action backbone.
        return [
            module_parameter_group(self.action_decoder, lr=lr, weight_decay=weight_decay),
            *parameter_groups(self.obs_encoder, lr=obs_lr, weight_decay=obs_weight_decay),
        ]
