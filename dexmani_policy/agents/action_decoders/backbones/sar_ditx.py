"""DiT-X with independent, action-conditioned retrieval from 3D scene patches."""

import torch
from torch import nn

from dexmani_policy.agents.obs_encoder.hand_query import HandKinematicQueryEncoder
from dexmani_policy.common.config import positive_float

from .ditx import DiTX, grouped_cross_attention
from .modules import WEIGHT_INIT_STD, add_temporal_embedding, initialize_linear


class ActionSpatialRetrieval(nn.Module):
    def __init__(self, hidden_dim: int, channels: int, num_heads: int, metric_value: bool) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        if channels % num_heads or (metric_value and self.head_dim <= 3):
            raise ValueError("Scene features must split evenly into heads with room for the value channels")
        self.metric_value = metric_value
        self.norm = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, channels)
        self.k_proj = nn.Linear(channels, channels)
        self.v_proj = nn.Linear(channels, channels - 3 * num_heads if metric_value else channels)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.out_proj = nn.Linear(channels, hidden_dim)
        self.gate = nn.Linear(hidden_dim, 1)

        self.apply(initialize_linear)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 0.05)

    def prepare_kv(self, scene, relative_xyz):
        k = self.k_proj(scene).unflatten(-1, (self.num_heads, self.head_dim))
        v = self.v_proj(scene).unflatten(-1, (self.num_heads, -1))
        if self.metric_value:
            xyz = relative_xyz.unsqueeze(2).expand(-1, -1, self.num_heads, -1)
            v = torch.cat((v, xyz.to(v.dtype)), dim=-1)
        return self.k_norm(k).transpose(1, 2), v.transpose(1, 2)

    def forward(self, x, context_kv):
        normalized = self.norm(x)
        update = grouped_cross_attention(self.q_proj(normalized), context_kv, self.q_norm)
        return self.gate(normalized).tanh() * self.out_proj(update)


class SARHQDiTX(DiTX):
    def __init__(
        self, *, obs_token_dim: int, n_obs_steps: int, retrieval_layers: list[int],
        retrieval_num_heads: int, metric_scale: float, metric_value: bool, **backbone,
    ) -> None:
        channels = obs_token_dim - 3
        super().__init__(obs_token_dim=channels, n_obs_steps=n_obs_steps, **backbone)
        self.metric_scale = positive_float(metric_scale, "metric_scale")
        self.scene_position_embedder = nn.Linear(3, channels)
        initialize_linear(self.scene_position_embedder)
        self.scene_frame_pos_embed = nn.Parameter(torch.empty(1, n_obs_steps, channels))
        nn.init.normal_(self.scene_frame_pos_embed, std=WEIGHT_INIT_STD)

        self.retrievals = nn.ModuleDict({
            str(layer): ActionSpatialRetrieval(
                self.context_embedder.out_features, channels, retrieval_num_heads, metric_value,
            )
            for layer in range(1, len(self.ditx_blocks) + 1) if layer in retrieval_layers
        })
        if len(self.retrievals) != len(retrieval_layers):
            raise ValueError("retrieval_layers must contain distinct 1-based DiT-X block indices")

    def prepare_context_kv(self, context):
        frames = context.unflatten(1, (self.scene_frame_pos_embed.shape[1], -1))
        num_hand = HandKinematicQueryEncoder.num_queries
        hand = frames[:, :, :num_hand, :-3].flatten(1, 2)
        hand_kv = super().prepare_context_kv(hand)

        patches = frames[:, :, num_hand:]
        # All frames use the latest wrist as origin and retain the robot base axes.
        wrist_xyz = frames[:, -1, :1, -3:].float()
        relative_xyz = (patches[..., -3:].float() - wrist_xyz.unsqueeze(1)) / self.metric_scale
        position = self.scene_position_embedder(relative_xyz)
        scene = (patches[..., :-3].to(position.dtype) + position).flatten(1, 2)
        scene = add_temporal_embedding(scene, self.scene_frame_pos_embed.to(scene.dtype))
        relative_xyz = relative_xyz.flatten(1, 2)
        scene_kv = {
            layer: retrieval.prepare_kv(scene, relative_xyz) for layer, retrieval in self.retrievals.items()
        }
        return hand_kv, scene_kv

    def forward_blocks(self, x, modulations, context, context_kv):
        hand_kv, scene_kv = self.prepare_context_kv(context) if context_kv is None else context_kv
        for index, (block, modulation) in enumerate(zip(self.ditx_blocks, modulations.unbind(1))):
            x = block(x, modulation, hand_kv[index])
            layer = str(index + 1)
            if layer in self.retrievals:
                x = x + self.retrievals[layer](x, scene_kv[layer])
        return x
