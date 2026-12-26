"""CordViP hand-object and arm-hand features with optional pretraining heads."""

from copy import deepcopy
from math import inf
from typing import Any

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F

from dexmani_policy.common.actions import arm_hand_dims
from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.observations import CordViPBatch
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
        to_q, to_k, to_v, out = self.linears
        q, k, v = (
            rearrange(x, "b n (h d) -> b h n d", h=self.heads) for x in (to_q(query), to_k(context), to_v(context))
        )
        update = F.scaled_dot_product_attention(q, k, v)
        return out(merge_heads(update))


class CordViPEncoder(nn.Module):
    """Encode robot-object interaction and arm-hand coordination across the history."""

    def __init__(self, n_obs_steps: int, pc_dim: int) -> None:
        super().__init__()
        self.n_obs_steps = n_obs_steps
        self.encoder_robot = GlobalPointNetEncoder(pc_dim, 1024)
        self.encoder_object = GlobalPointNetEncoder(pc_dim, 1024)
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
        robot_pc = self.encoder_robot(observations["hand_pointcloud"])
        object_pc = self.encoder_object(observations["object_pointcloud"])
        robot_embedding = robot_pc + self.transformer_robot(robot_pc, object_pc)
        object_embedding = object_pc + self.transformer_object(object_pc, robot_pc)
        return robot_embedding, object_embedding

    def encode_joints(
        self, joint_state: torch.Tensor, *, joint_history_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        arm, hand = joint_state.split((ARM_DIM, HAND_DIM), dim=-1)
        joint_hand = self.hand_projection(hand)
        joint_arm = self.arm_projection(arm)
        arm_context, hand_context = joint_arm, joint_hand
        if joint_history_mask is not None:
            # Each pretraining head sees the opposite limb and only its own past.
            past = joint_history_mask.unsqueeze(-1)
            arm_context = torch.where(past, joint_arm, self.arm_projection.bias.to(joint_arm.dtype))
            hand_context = torch.where(past, joint_hand, self.hand_projection.bias.to(joint_hand.dtype))
        hand_embedding = joint_hand + self.attn_hand(joint_hand, arm_context)
        arm_embedding = joint_arm + self.attn_arm(joint_arm, hand_context)
        return hand_embedding, arm_embedding

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        obs = {key: value.unflatten(0, (-1, self.n_obs_steps)) for key, value in observations.items()}
        obs_features = (*self.encode_points(obs), *self.encode_joints(obs["joint_state"]))
        return torch.cat(obs_features, dim=-1).flatten(1)


class PointContactHead(nn.Module):
    """Predict one contact score per object point conditioned on the hand and object."""

    def __init__(self, context_dim: int) -> None:
        super().__init__()
        self.point_projection = nn.Linear(3, 128)
        self.context_projection = nn.Linear(context_dim, 128)
        self.score = build_mlp([128, 64, 1], activation=nn.ReLU, normalize=False)

    def forward(self, object_points: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        features = self.point_projection(object_points) + self.context_projection(context).unsqueeze(-2)
        return self.score(F.relu(features)).squeeze(-1)


class CordViPPretrainModel(nn.Module):
    """Learn interaction features from contact labels and cross-limb joint prediction."""

    def __init__(
        self,
        shape_meta: dict[str, Any],
        normalization: dict[str, str],
        *,
        n_obs_steps: int,
        contact_loss_weight: float,
        arm_loss_weight: float,
        hand_loss_weight: float,
    ) -> None:
        super().__init__()
        weights = (contact_loss_weight, arm_loss_weight, hand_loss_weight)
        if not all(0 <= weight < inf for weight in weights) or not any(weights):
            raise ValueError("Loss weights must be finite, nonnegative, and at least one positive")
        self.encoder = CordViPEncoder(n_obs_steps, pc_dim=shape_meta["hand_pointcloud"][-1])
        self.normalizer = LinearNormalizer(shape_meta, normalization)

        robot_dim, object_dim, hand_dim, arm_dim = self.encoder.output_dims
        visual_dim = robot_dim + object_dim

        # The arm and hand heads observe the opposite limb.
        def joint_head(context_dim: int, output_dim: int) -> nn.Sequential:
            width = n_obs_steps * (visual_dim + context_dim)
            return build_mlp([width, 512, 256, 64, output_dim], activation=nn.ReLU, normalize=False)

        if arm_loss_weight:
            self.arm_head = joint_head(hand_dim, ARM_DIM)
        if hand_loss_weight:
            self.hand_head = joint_head(arm_dim, HAND_DIM)
        if contact_loss_weight:
            self.contact_head = PointContactHead(visual_dim)
        self.contact_loss_weight = contact_loss_weight
        self.arm_loss_weight = arm_loss_weight
        self.hand_loss_weight = hand_loss_weight

    def forward(self, batch: CordViPBatch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        obs = self.normalizer.normalize(batch["obs"])
        robot_pc, object_pc = self.encoder.encode_points(obs)
        loss = robot_pc.new_zeros(())
        losses = {}
        if self.arm_loss_weight or self.hand_loss_weight:
            joints = obs["joint_state"]
            hand, arm = self.encoder.encode_joints(joints, joint_history_mask=batch["joint_history_mask"])
            arm_target, hand_target = joints[:, -1].split((ARM_DIM, HAND_DIM), dim=-1)

            def joint_context(other_limb: torch.Tensor) -> torch.Tensor:
                return torch.cat((robot_pc.flatten(1), object_pc.flatten(1), other_limb.flatten(1)), dim=1)

            if self.arm_loss_weight:
                losses["arm"] = F.mse_loss(self.arm_head(joint_context(hand)), arm_target)
                loss = loss + self.arm_loss_weight * losses["arm"]
            if self.hand_loss_weight:
                losses["hand"] = F.mse_loss(self.hand_head(joint_context(arm)), hand_target)
                loss = loss + self.hand_loss_weight * losses["hand"]
        if self.contact_loss_weight:
            contact = self.contact_head(obs["object_pointcloud"], torch.cat((robot_pc, object_pc), dim=-1))
            losses["contact"] = F.mse_loss(contact, batch["contact_map"])
            loss = loss + self.contact_loss_weight * losses["contact"]
        return loss, losses
