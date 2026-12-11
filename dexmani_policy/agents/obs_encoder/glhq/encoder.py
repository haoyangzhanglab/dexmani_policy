from collections.abc import Sequence
from typing import Literal

import torch
from torch import nn

from dexmani_policy.agents.action_decoders.backbones.modules import initialize_linear
from dexmani_policy.agents.obs_encoder.pointcloud.point_transformer import (
    PointTransformerEncoder,
)
from dexmani_policy.agents.obs_encoder.proprio import StateEncoder
from dexmani_policy.agents.obs_encoder.rgb.build import build_rgb_encoder

from .attention import SelfAttentionBlock
from .geometry import GeometryCrossAttention
from .hand import HandKinematicQueryEncoder, PerFingerForceGate
from .resampler import GlobalRGBResampler


class GLHQObservationEncoder(nn.Module):
    def __init__(
        self,
        n_obs_steps: int,
        pc_dim: int,
        num_points: int,
        fps_random_config: dict,
        pc_encoder_config: dict,
        hand_position_num_bands: int,
        hand_position_scale: float,
        geometry_attention_config: dict,
        hand_coordination_config: dict,
        modality_embedding: bool,
        qk_norm: bool,
        rgb_backbone_name: Literal["dino"] | None = None,
        rgb_backbone_config: dict | None = None,
        rgb_resampler_config: dict | None = None,
        state_key: str | None = None,
        state_dim: int | None = None,
        state_hidden_dims: Sequence[int] = (128,),
        tactile_hidden_dim: int | None = None,
        tactile_force_scale: Sequence[float] = (1.0, 1.0, 1.0),
        tactile_residual_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_obs_steps = n_obs_steps
        self.scene_encoder = PointTransformerEncoder(
            input_channels=pc_dim,
            num_points=num_points,
            fps_random_config=fps_random_config,
            **pc_encoder_config,
        )
        channels = self.out_dim = self.scene_encoder.out_dim
        fused_dim = (1 + len(self.scene_encoder.spatial_encoder.blocks)) * channels
        self.scene_fusion = nn.Sequential(
            nn.LayerNorm(fused_dim), nn.Linear(fused_dim, channels), nn.GELU(), nn.LayerNorm(channels)
        ).apply(initialize_linear)
        self.kinematics = HandKinematicQueryEncoder(channels, hand_position_num_bands, hand_position_scale)
        self.tactile = (
            None
            if tactile_hidden_dim is None
            else PerFingerForceGate(channels, tactile_hidden_dim, tactile_force_scale, tactile_residual_scale)
        )
        self.geometry = GeometryCrossAttention(channels, **{"qk_norm": qk_norm, **geometry_attention_config})
        coord = {"qk_norm": qk_norm, **hand_coordination_config}
        depth = coord.pop("depth")
        if depth < 0:
            raise ValueError("hand coordination depth must be nonnegative")
        self.coordination = nn.Sequential(*(SelfAttentionBlock(channels, **coord) for _ in range(depth)))
        self.hand_norm = nn.LayerNorm(channels)
        self.rgb_encoder = None
        if rgb_backbone_name is not None:
            if rgb_resampler_config is None:
                raise ValueError("GLHQ RGB requires rgb_resampler_config")
            self.rgb_encoder, self.image_processor = build_rgb_encoder(rgb_backbone_name, rgb_backbone_config)
            self.resampler = GlobalRGBResampler(
                self.rgb_encoder.out_dim, **{"qk_norm": qk_norm, **rgb_resampler_config}
            )
        self.state_key = state_key
        if state_key is not None:
            if state_dim is None:
                raise ValueError(f"Missing inferred state_dim for {state_key}")
            self.state_encoder = StateEncoder(state_dim, channels, state_hidden_dims)
            self.state_norm = nn.LayerNorm(channels)
        self.type_embeddings = None
        if modality_embedding:
            count = 1 + int(rgb_backbone_name is not None) + int(state_key is not None)
            self.type_embeddings = nn.Parameter(torch.empty(count, channels))
            nn.init.normal_(self.type_embeddings, std=0.02)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        layers, centers = self.scene_encoder(obs["point_cloud"])
        scene = self.scene_fusion(torch.cat(layers, dim=-1))
        hand, xyz, rotation = self.kinematics(obs["eef_pose"], obs["fingertip_xyz"])
        if self.tactile is not None:
            hand = self.tactile(hand, obs["finger_tactile_force"])
        hand = self.geometry(hand, xyz, rotation, scene, centers)
        branches = [self.hand_norm(self.coordination(hand))]
        if self.rgb_encoder is not None:
            rgb = self.image_processor.process_images(obs["rgb"])
            branches.append(self.resampler(self.rgb_encoder(rgb, return_patches=True)))
        if self.state_key is not None:
            branches.append(self.state_norm(self.state_encoder(obs[self.state_key])).unsqueeze(1))
        if self.type_embeddings is not None:
            branches = [x + embedding.to(x.dtype) for x, embedding in zip(branches, self.type_embeddings)]
        return torch.cat(branches, dim=1).unflatten(0, (-1, self.n_obs_steps)).flatten(1, 2)
