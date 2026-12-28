"""Train and export the CordViP observation encoder."""

from __future__ import annotations

from math import inf
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.common.io import module_state, save_checkpoint
from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.datasets.variants.cordvip import CordViPBatch, CordViPDataset
from dexmani_policy.models.layers import build_mlp
from dexmani_policy.models.obs.cordvip import ARM_DIM, HAND_DIM, CordViPEncoder
from dexmani_policy.training.pretrain import pretraining_config
from dexmani_policy.training.trainer import train_precision, train_steps


class ContactHead(nn.Module):
    """Predict one contact score per object point conditioned on the hand and object."""

    def __init__(self, context_dim: int) -> None:
        super().__init__()
        self.point_projection = nn.Linear(3, 128)
        self.context_projection = nn.Linear(context_dim, 128)
        self.score = build_mlp([128, 64, 1], activation=nn.ReLU, normalize=False)

    def forward(self, object_points: Tensor, context: Tensor) -> Tensor:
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

        self.encoder = CordViPEncoder(n_obs_steps)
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

    def forward(self, batch: CordViPBatch) -> tuple[Tensor, dict[str, Tensor]]:
        obs = self.normalizer.normalize(batch["obs"])
        robot_embedding, object_embedding = self.encoder.encode_points(obs)
        loss = robot_embedding.new_zeros(())
        losses = {}

        if self.arm_loss_weight or self.hand_loss_weight:
            joints = obs["joint_state"]
            hand_embedding, arm_embedding = self.encoder.encode_joints(
                joints, joint_history_mask=batch["joint_history_mask"]
            )
            arm_target, hand_target = joints[:, -1].split((ARM_DIM, HAND_DIM), dim=-1)

            def joint_context(other_limb: Tensor) -> Tensor:
                return torch.cat(
                    (robot_embedding.flatten(1), object_embedding.flatten(1), other_limb.flatten(1)), dim=1
                )

            if self.arm_loss_weight:
                arm_pred = self.arm_head(joint_context(hand_embedding))
                losses["arm"] = F.mse_loss(arm_pred, arm_target)
                loss = loss + self.arm_loss_weight * losses["arm"]

            if self.hand_loss_weight:
                hand_pred = self.hand_head(joint_context(arm_embedding))
                losses["hand"] = F.mse_loss(hand_pred, hand_target)
                loss = loss + self.hand_loss_weight * losses["hand"]

        if self.contact_loss_weight:
            visual_context = torch.cat((robot_embedding, object_embedding), dim=-1)
            contact_pred = self.contact_head(obs["object_pointcloud"], visual_context)
            losses["contact"] = F.mse_loss(contact_pred, batch["contact_map"])
            loss = loss + self.contact_loss_weight * losses["contact"]

        return loss, losses


def export_encoder(path: Path, state: dict[str, Tensor], cfg: dict[str, Any]) -> None:
    windows = cfg["training_windows"]
    save_checkpoint(
        path,
        {
            "encoder_state": module_state(state, "encoder"),
            "pretraining": pretraining_config(cfg, model=cfg["model"], history_steps=cfg["dataset"]["history_steps"]),
            "normalizer_state": module_state(state, "normalizer"),
            "normalization": cfg["normalization"],
            "data_processing": cfg["data_processing"],
            "task_name": cfg["task_name"],
            "episodes": windows["episodes"],
            "annotations": windows.get("annotations", {}),
        },
    )
    print(f"Saved {path}")


def train_cordvip(cfg: dict[str, Any], *, checkpoint: dict[str, Any] | None = None) -> None:
    training = cfg["training"]
    path = Path(cfg["output_dir"]) / "encoder.pt"
    if checkpoint is not None and checkpoint["global_step"] == training["total_steps"]:
        if not path.exists():
            export_encoder(path, checkpoint["model_state"], checkpoint["effective_config"])
        return

    dataset = CordViPDataset(cfg)
    dataset.bind_config(cfg, resume=checkpoint is not None)

    with train_precision(training):
        model = CordViPPretraining(
            dataset.shape_meta, cfg["normalization"], n_obs_steps=dataset.n_obs_steps, **cfg["model"]
        )

        if checkpoint is None:
            dataset.fit_normalizer(model.normalizer)
        else:
            model.load_state_dict(checkpoint["model_state"], assign=True)
            model.normalizer.validate()

        model.to(device=training["device"], dtype=torch.float32)
        optimizer = torch.optim.AdamW(model.parameters(), **cfg["optimizer"])
        step = train_steps(cfg, dataset, model, optimizer, checkpoint=checkpoint)

        if step == training["total_steps"]:
            export_encoder(path, model.state_dict(), cfg)
