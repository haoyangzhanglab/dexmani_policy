# CordViP: xuanxuanzzzii/cordvip@ad6d441abe7b0480cf79b0311db266965c1313b6.

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from dexmani_policy.model.layers import build_mlp
from dexmani_policy.model.vision.pointnet import GlobalPointNet


class CrossAttentionTransformer(nn.Module):
    def __init__(self, emb_dim):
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
    def __init__(self, features):
        super().__init__(features, eps=1e-6)

    def forward(self, x):
        # Sample std and eps outside the square root are part of the original model.
        std, mean = torch.std_mean(x, dim=-1, correction=1, keepdim=True)
        return self.weight * (x - mean) / (std + self.eps) + self.bias


class CordViPAttention(nn.Module):
    def __init__(self, heads, features):
        super().__init__()
        self.heads = heads
        linear = nn.Linear(features, features)
        self.linears = nn.ModuleList([linear, *(deepcopy(linear) for _ in range(3))])

    def forward(self, query, context):
        q, k, v = [
            linear(x).unflatten(-1, (self.heads, -1)).transpose(1, 2)
            for linear, x in zip(self.linears, (query, context, context))
        ]
        update = F.scaled_dot_product_attention(q, k, v)
        return self.linears[-1](update.transpose(1, 2).flatten(2))


class CordViPEncoder(nn.Module):
    """Encode robot-object interaction and arm-hand coordination across the history."""

    def __init__(self, n_obs_steps: int, pc_dim: int):
        super().__init__()
        self.n_obs_steps = n_obs_steps
        self.encoder_robot = GlobalPointNet(pc_dim, 1024)
        self.encoder_object = GlobalPointNet(pc_dim, 1024)
        self.transformer_robot = CrossAttentionTransformer(emb_dim=1024)
        self.transformer_object = CrossAttentionTransformer(emb_dim=1024)
        self.hand_projection = nn.Linear(12, 64)
        self.arm_projection = nn.Linear(7, 64)
        self.attn_hand = CrossAttentionTransformer(emb_dim=64)
        self.attn_arm = CrossAttentionTransformer(emb_dim=64)

        self.output_dims = (
            self.encoder_robot.out_dim, self.encoder_object.out_dim,
            self.hand_projection.out_features, self.arm_projection.out_features,
        )
        self.out_dim = n_obs_steps * sum(self.output_dims)

    def encode_points(self, observations):
        robot_points = observations["hand_pointcloud"]
        object_points = observations["object_pointcloud"]
        batch_size = robot_points.shape[0]
        robot_pc = self.encoder_robot(robot_points.flatten(0, 1)).unflatten(0, (batch_size, -1))
        object_pc = self.encoder_object(object_points.flatten(0, 1)).unflatten(0, (batch_size, -1))
        robot_embedding = robot_pc + self.transformer_robot(robot_pc, object_pc)
        object_embedding = object_pc + self.transformer_object(object_pc, robot_pc)
        return robot_embedding, object_embedding

    def encode_joints(self, joint_state, *, joint_history_mask=None):
        joint_hand = self.hand_projection(joint_state[:, :, 7:19])
        joint_arm = self.arm_projection(joint_state[:, :, :7])
        arm_context, hand_context = joint_arm, joint_hand
        if joint_history_mask is not None:
            # Each pretraining head sees the opposite limb and only its own past.
            past = joint_history_mask.unsqueeze(-1)
            arm_context = torch.where(past, joint_arm, self.arm_projection.bias.to(joint_arm.dtype))
            hand_context = torch.where(past, joint_hand, self.hand_projection.bias.to(joint_hand.dtype))
        hand_embedding = joint_hand + self.attn_hand(joint_hand, arm_context)
        arm_embedding = joint_arm + self.attn_arm(joint_arm, hand_context)
        return hand_embedding, arm_embedding

    def forward(self, observations):
        obs = {key: value.unflatten(0, (-1, self.n_obs_steps)) for key, value in observations.items()}
        features = (*self.encode_points(obs), *self.encode_joints(obs["joint_state"]))
        return torch.cat(features, dim=-1).flatten(1)
