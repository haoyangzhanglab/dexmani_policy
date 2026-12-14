"""Kinematics-anchored hand queries with lightweight tactile and 3D geometry conditioning."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from dexmani_policy.agents.backbones.ditx import DiTX
from dexmani_policy.agents.decoders.flow_matching import build_ditx_flow
from dexmani_policy.agents.embeddings import FourierPositionEncoding
from dexmani_policy.agents.encoders.pointcloud.transformer import PointTransformerEncoder
from dexmani_policy.agents.layers import build_mlp
from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.common.observations import NUM_FINGERTIPS, NUM_HAND_KEYPOINTS
from dexmani_policy.common.rotation import rotation_6d_to_matrix
from dexmani_policy.common.validation import nonnegative_float


class HandQueryFlowMatch(Policy):
    """Flow matching with spatial hand queries and optional fingertip force conditioning."""

    include_scene = False
    backbone_class: type[DiTX] = DiTX
    required_identity_fields = frozenset({"point_cloud", "eef_pose", "fingertip_xyz", "finger_tactile_force"})
    supports_rtc = True
    supported_action_keys = ("action",)

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict,
    ) -> None:
        if action_dim != 19:
            raise ValueError(f"{type(self).__name__} requires joint action=7+12")

        obs_encoder = HandQueryEncoder(
            n_obs_steps=n_obs_steps, include_scene=self.include_scene, **encoder,
        )
        action_decoder = build_ditx_flow(
            self.backbone_class, obs_encoder, horizon, action_dim, backbone, decoder,
        )
        super().__init__(obs_encoder, action_decoder, horizon, n_obs_steps)


class HandQueryEncoder(nn.Module):
    """The wrist and five fingertips query the scene. Only fingertips receive optional tactile input."""

    def __init__(
        self,
        *,
        pc_dim: int, num_points: int, n_obs_steps: int,
        pc_encoder_config: dict, fps_random_start: bool,
        hand_position_num_bands: int, hand_position_scale: float,
        use_tactile: bool, tactile_hidden_dim: int,
        tactile_force_scale: Sequence[float], tactile_residual_scale: float,
        geometry_num_heads: int, geometry_num_bands: int,
        geometry_scale: float, geometry_hidden_dim: int,
        include_scene: bool,
    ) -> None:
        super().__init__()
        self.n_obs_steps = n_obs_steps
        self.scene_encoder = PointTransformerEncoder(
            input_channels=pc_dim, num_points=num_points, fps_random_start=fps_random_start, **pc_encoder_config,
        )
        channels = self.scene_encoder.out_dim

        self.hand_encoder = KinematicHandQueries(channels, hand_position_num_bands, hand_position_scale)
        self.tactile_gate = None
        if use_tactile:
            self.tactile_gate = PerFingerForceGate(
                channels, tactile_hidden_dim, force_scale=tactile_force_scale, residual_scale=tactile_residual_scale,
            )
        self.geometry_attention = GeometryAwareCrossAttention(
            channels, num_heads=geometry_num_heads,
            num_scene_features=len(self.scene_encoder.spatial_encoder.blocks) + 1,
            geometry_num_bands=geometry_num_bands, geometry_scale=geometry_scale,
            geometry_hidden_dim=geometry_hidden_dim,
        )
        self.include_scene = include_scene
        self.out_dim = channels + 3 if include_scene else channels

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        scene_features, scene_xyz = self.scene_encoder(obs["point_cloud"])
        hand_queries, hand_xyz = self.hand_encoder(obs["eef_pose"], obs["fingertip_xyz"])
        if self.tactile_gate is not None:
            hand_queries = self.tactile_gate(hand_queries, obs["finger_tactile_force"])
        hand_tokens = self.geometry_attention(hand_queries, hand_xyz, scene_features, scene_xyz)
        if self.include_scene:
            # SAR-HQ retrieves scene features and uses XYZ in the robot base frame.
            hand = torch.cat((hand_tokens, hand_xyz), dim=-1)
            scene = torch.cat((scene_features[-1], scene_xyz), dim=-1)
            hand_tokens = torch.cat((hand, scene), dim=1)
        return hand_tokens.unflatten(0, (-1, self.n_obs_steps)).flatten(1, 2)


class KinematicHandQueries(nn.Module):
    """Encode wrist + five fingertips while retaining base- and wrist-frame geometry."""

    def __init__(self, channels: int, position_num_bands: int, position_scale: float) -> None:
        super().__init__()
        self.position_encoding = FourierPositionEncoding(position_num_bands, position_scale)
        self.orientation_encoder = build_mlp([6, channels, channels], activate_last=True)
        self.finger_embedding = nn.Embedding(NUM_HAND_KEYPOINTS, channels)
        input_dim = 2 * self.position_encoding.out_dim + 2 * channels
        self.query_encoder = build_mlp([input_dim, channels, channels], activate_last=True)

    def forward(
        self,
        eef_pose: torch.Tensor,
        fingertip_xyz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        wrist_xyz, wrist_rot6d = eef_pose.float().split((3, 6), dim=-1)
        wrist_xyz = wrist_xyz.unsqueeze(1)
        keypoints_xyz = torch.cat((wrist_xyz, fingertip_xyz.float()), dim=1)
        # Keep metric offsets in FP32 before applying the high-frequency Fourier bands.
        with torch.autocast(device_type=wrist_xyz.device.type, enabled=False):
            rotation = rotation_6d_to_matrix(wrist_rot6d)
            relative_xyz = (keypoints_xyz - wrist_xyz) @ rotation

        positions = torch.stack((keypoints_xyz, relative_xyz), dim=-2)
        position_features = self.position_encoding(positions).flatten(-2)
        orientation = self.orientation_encoder(wrist_rot6d).unsqueeze(1).expand(-1, NUM_HAND_KEYPOINTS, -1)
        finger_features = self.finger_embedding.weight.expand(eef_pose.shape[0], -1, -1)

        queries = self.query_encoder(torch.cat((position_features, orientation, finger_features), dim=-1))
        return queries, keypoints_xyz


class PerFingerForceGate(nn.Module):
    """Use local 3D fingertip force as a small residual condition on its matching query."""

    def __init__(
        self, channels: int, hidden_dim: int, force_scale: Sequence[float], residual_scale: float,
    ) -> None:
        super().__init__()
        scale = torch.as_tensor(tuple(force_scale), dtype=torch.float32)
        if scale.shape != (3,) or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("force_scale must contain three finite positive values")
        self.register_buffer("force_scale", scale, persistent=False)
        self.force_encoder = nn.Sequential(
            nn.Linear(3, hidden_dim, bias=False),
            nn.GELU(),
            nn.Linear(hidden_dim, channels, bias=False),
        )
        self.force_projection = nn.Linear(channels, channels, bias=False)
        self.finger_embedding = nn.Embedding(NUM_FINGERTIPS, channels)
        gate_hidden = max(channels // 2, 16)
        self.gate = build_mlp([2 * channels, gate_hidden, 1], normalize=False)
        self.residual_scale = nn.Parameter(torch.tensor(nonnegative_float(residual_scale, "residual_scale")))

    def forward(self, hand_queries: torch.Tensor, fingertip_force: torch.Tensor) -> torch.Tensor:
        force = fingertip_force.float() / self.force_scale
        force_tokens = self.force_encoder(force)
        finger_embedding = self.finger_embedding.weight.to(force_tokens.dtype)
        wrist, fingers = hand_queries.split((1, NUM_FINGERTIPS), dim=1)
        gate_input = torch.cat((fingers.to(force_tokens.dtype), force_tokens + finger_embedding), dim=-1)
        gate = torch.sigmoid(self.gate(gate_input)).to(fingers.dtype)
        force_delta = self.force_projection(force_tokens).to(hand_queries.dtype)
        updated_fingers = torch.addcmul(fingers, gate * self.residual_scale.to(fingers.dtype), force_delta)
        return torch.cat((wrist, updated_fingers), dim=1)


class GeometryAwareCrossAttention(nn.Module):
    """Hand queries retrieve point features with a learned relative-3D attention bias."""

    def __init__(
        self, channels: int, num_heads: int, num_scene_features: int,
        geometry_num_bands: int, geometry_scale: float, geometry_hidden_dim: int,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads

        fused_dim = channels * num_scene_features
        self.scene_feature_fusion = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, channels),
            nn.GELU(),
            nn.LayerNorm(channels),
        )
        self.query_norm = nn.LayerNorm(channels)
        self.key_norm = nn.LayerNorm(channels)
        self.query_projection = nn.Linear(channels, channels, bias=False)
        self.key_projection = nn.Linear(channels, channels, bias=False)
        self.value_projection = nn.Linear(channels, channels, bias=False)
        self.output_projection = nn.Linear(channels, channels)

        self.geometry_encoding = FourierPositionEncoding(geometry_num_bands, geometry_scale, include_distance=True)
        self.geometry_bias = build_mlp(
            [self.geometry_encoding.out_dim, geometry_hidden_dim, num_heads], normalize=False,
        )
        # Start from ordinary cross-attention and let training learn the useful metric bias.
        nn.init.zeros_(self.geometry_bias[-1].weight)
        nn.init.zeros_(self.geometry_bias[-1].bias)

        self.output_norm = nn.LayerNorm(channels)
        self.ffn_norm = nn.LayerNorm(channels)
        self.ffn = build_mlp([channels, 2 * channels, channels], normalize=False)

    def forward(
        self, hand_queries: torch.Tensor, hand_xyz: torch.Tensor,
        scene_features: tuple[torch.Tensor, ...], scene_xyz: torch.Tensor,
    ) -> torch.Tensor:
        scene_tokens = self.scene_feature_fusion(torch.cat(scene_features, dim=-1))

        heads = (self.num_heads, -1)
        query = self.query_projection(self.query_norm(hand_queries)).unflatten(-1, heads).transpose(1, 2)
        key = self.key_projection(self.key_norm(scene_tokens)).unflatten(-1, heads).transpose(1, 2)
        value = self.value_projection(scene_tokens).unflatten(-1, heads).transpose(1, 2)

        relative_xyz = scene_xyz.unsqueeze(1) - hand_xyz.unsqueeze(2)
        geometry_input = self.geometry_encoding(relative_xyz)
        # Fused SDPA needs unit stride along the scene-token dimension.
        attention_bias = self.geometry_bias(geometry_input).permute(0, 3, 1, 2).contiguous()
        update = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_bias)
        update = update.transpose(1, 2).flatten(2)

        hand_queries = self.output_norm(hand_queries + self.output_projection(update))
        return hand_queries + self.ffn(self.ffn_norm(hand_queries))
