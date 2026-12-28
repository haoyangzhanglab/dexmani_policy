"""Hand-object and arm-hand features shared by CordViP pretraining and diffusion."""

from copy import deepcopy

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F

from dexmani_policy.common.actions import arm_hand_dims
from dexmani_policy.models.layers import build_mlp, merge_heads
from dexmani_policy.models.obs.pointcloud.pointnet import GlobalPointNetEncoder

ARM_DIM, HAND_DIM = arm_hand_dims(19)


class CrossAttentionTransformer(nn.Module):
    """Encode context tokens before updating queries with self- and cross-attention."""

    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        self.encoder_attention = CordViPAttention(4, emb_dim)
        self.encoder_ffn = build_mlp([emb_dim, 1024, emb_dim], activation=nn.ReLU, normalize=False)

        # Start with identical weights and train each attention and FFN independently.
        self.decoder_attention = deepcopy(self.encoder_attention)
        self.cross_attention = deepcopy(self.encoder_attention)
        self.decoder_ffn = deepcopy(self.encoder_ffn)

        self.encoder_norm1 = SampleLayerNorm(emb_dim)
        self.encoder_norm2 = SampleLayerNorm(emb_dim)
        self.encoder_norm = SampleLayerNorm(emb_dim)

        self.decoder_norm1 = SampleLayerNorm(emb_dim)
        self.decoder_norm2 = SampleLayerNorm(emb_dim)
        self.decoder_norm3 = SampleLayerNorm(emb_dim)
        self.decoder_norm = SampleLayerNorm(emb_dim)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        normalized = self.encoder_norm1(context)
        context = context + self.encoder_attention(normalized, normalized)
        context = self.encoder_norm(context + self.encoder_ffn(self.encoder_norm2(context)))

        normalized = self.decoder_norm1(query)
        query = query + self.decoder_attention(normalized, normalized)
        query = query + self.cross_attention(self.decoder_norm2(query), context)
        return self.decoder_norm(query + self.decoder_ffn(self.decoder_norm3(query)))


class SampleLayerNorm(nn.LayerNorm):
    """Normalize with the sample standard deviation used by CordViP."""

    def __init__(self, features: int) -> None:
        super().__init__(features, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Sample std and eps outside the square root are part of the original model.
        std, mean = torch.std_mean(x, dim=-1, correction=1, keepdim=True)
        return self.weight * (x - mean) / (std + self.eps) + self.bias


class CordViPAttention(nn.Module):
    """Multi-head attention with independent, identically initialized projections."""

    def __init__(self, heads: int, features: int) -> None:
        super().__init__()
        self.heads = heads
        linear = nn.Linear(features, features)
        self.linears = nn.ModuleList([linear, *(deepcopy(linear) for _ in range(3))])

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        to_q, to_k, to_v, out_proj = self.linears
        q, k, v = (
            rearrange(x, "b n (h d) -> b h n d", h=self.heads) for x in (to_q(query), to_k(context), to_v(context))
        )
        update = F.scaled_dot_product_attention(q, k, v)
        return out_proj(merge_heads(update))


class CordViPEncoder(nn.Module):
    """Encode robot-object interaction and arm-hand coordination across the history."""

    def __init__(self, n_obs_steps: int) -> None:
        super().__init__()
        self.n_obs_steps = n_obs_steps

        self.encoder_robot = GlobalPointNetEncoder(3, 1024)
        self.encoder_object = GlobalPointNetEncoder(3, 1024)
        self.transformer_robot = CrossAttentionTransformer(emb_dim=1024)
        self.transformer_object = CrossAttentionTransformer(emb_dim=1024)

        self.hand_projection = nn.Linear(HAND_DIM, 64)
        self.arm_projection = nn.Linear(ARM_DIM, 64)
        self.attn_hand = CrossAttentionTransformer(emb_dim=64)
        self.attn_arm = CrossAttentionTransformer(emb_dim=64)

        self.output_dims = (
            self.encoder_robot.out_dim,
            self.encoder_object.out_dim,
            self.hand_projection.out_features,
            self.arm_projection.out_features,
        )
        self.out_dim = n_obs_steps * sum(self.output_dims)

    def encode_points(self, observations: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        robot_features = self.encoder_robot(observations["hand_pointcloud"])
        object_features = self.encoder_object(observations["object_pointcloud"])

        robot_embedding = robot_features + self.transformer_robot(robot_features, object_features)
        object_embedding = object_features + self.transformer_object(object_features, robot_features)
        return robot_embedding, object_embedding

    def encode_joints(
        self, joint_state: torch.Tensor, *, joint_history_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        arm, hand = joint_state.split((ARM_DIM, HAND_DIM), dim=-1)
        hand_features = self.hand_projection(hand)
        arm_features = self.arm_projection(arm)
        arm_context, hand_context = arm_features, hand_features

        if joint_history_mask is not None:
            # Each pretraining head sees the opposite limb and only its own past.
            past = joint_history_mask.unsqueeze(-1)
            arm_context = torch.where(past, arm_features, self.arm_projection.bias.to(arm_features.dtype))
            hand_context = torch.where(past, hand_features, self.hand_projection.bias.to(hand_features.dtype))

        hand_embedding = hand_features + self.attn_hand(hand_features, arm_context)
        arm_embedding = arm_features + self.attn_arm(arm_features, hand_context)
        return hand_embedding, arm_embedding

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        obs = {key: value.unflatten(0, (-1, self.n_obs_steps)) for key, value in observations.items()}
        obs_features = (*self.encode_points(obs), *self.encode_joints(obs["joint_state"]))
        return torch.cat(obs_features, dim=-1).flatten(1)
