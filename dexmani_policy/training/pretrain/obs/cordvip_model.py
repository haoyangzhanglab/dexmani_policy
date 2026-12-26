"""CordViP pretraining heads for cross-limb prediction and object contact."""

from math import inf
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.observations import CordViPBatch
from dexmani_policy.models.layers import build_mlp
from dexmani_policy.models.obs.encoders.cordvip import ARM_DIM, HAND_DIM, CordViPEncoder


class ContactHead(nn.Module):
    """Predict one contact score per object point conditioned on the hand and object."""

    def __init__(self, context_dim: int) -> None:
        super().__init__()
        self.point_projection = nn.Linear(3, 128)
        self.context_projection = nn.Linear(context_dim, 128)
        self.score = build_mlp([128, 64, 1], activation=nn.ReLU, normalize=False)

    def forward(self, object_points: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        features = self.point_projection(object_points) + self.context_projection(context).unsqueeze(-2)
        return self.score(F.relu(features)).squeeze(-1)


class CordViPPretraining(nn.Module):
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
            self.contact_head = ContactHead(visual_dim)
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
