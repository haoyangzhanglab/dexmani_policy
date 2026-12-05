# CordViP: xuanxuanzzzii/cordvip@ad6d441abe7b0480cf79b0311db266965c1313b6.

import math

import torch
from torch import nn
from torch.nn import functional as F

from dexmani_policy.agents.modules import build_mlp
from dexmani_policy.agents.obs_encoder.interaction.correspondence import (
    ContactCoordinationEncoder,
)
from dexmani_policy.common.normalizer import (
    LinearNormalizer,
    normalization_feature_shapes,
)


class PointContactHead(nn.Module):
    def __init__(self, context_dim: int):
        super().__init__()
        self.point_projection = nn.Linear(3, 128)
        self.context_projection = nn.Linear(context_dim, 128)
        self.score = build_mlp(
            [128, 64, 1], activation=nn.ReLU, normalize=False,
        )

    def forward(self, object_points: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        features = self.point_projection(object_points) + self.context_projection(context).unsqueeze(-2)
        return self.score(F.relu(features)).squeeze(-1)


class CordViP(nn.Module):
    def __init__(
        self, normalization, n_obs_steps=4,
        contact_loss_weight=1.0, arm_loss_weight=1.0, hand_loss_weight=1.0,
    ):
        super().__init__()
        weights = (contact_loss_weight, arm_loss_weight, hand_loss_weight)
        if any(not math.isfinite(w) or w < 0 for w in weights) or not any(w > 0 for w in weights):
            raise ValueError("Loss weights must be finite, nonnegative, and at least one positive")
        self.encoder = ContactCoordinationEncoder()
        self.n_obs_steps = n_obs_steps
        dims = {"hand_pointcloud": 3, "object_pointcloud": 3, "joint_state": 19}
        self.normalizer = LinearNormalizer(normalization_feature_shapes(dims, normalization))

        robot_dim, object_dim, hand_dim, arm_dim = self.encoder.output_dims
        visual_dim = robot_dim + object_dim
        # The pretraining recipe cross-conditions arm and hand prediction.
        if arm_loss_weight > 0:
            self.arm_head = build_mlp(
                [n_obs_steps * (visual_dim + hand_dim), 512, 256, 64, 7], activation=nn.ReLU, normalize=False,
            )
        if hand_loss_weight > 0:
            self.hand_head = build_mlp(
                [n_obs_steps * (visual_dim + arm_dim), 512, 256, 64, 12], activation=nn.ReLU, normalize=False,
            )
        if contact_loss_weight > 0:
            self.contact_head = PointContactHead(visual_dim)
        self.contact_loss_weight = contact_loss_weight
        self.arm_loss_weight = arm_loss_weight
        self.hand_loss_weight = hand_loss_weight

    def forward(self, batch, *, log_metrics=True):
        obs = {
            key: self.normalizer[key].normalize(value) if key in self.normalizer.fields else value
            for key, value in batch["obs"].items()
        }
        robot_pc, object_pc, hand_state, arm_state = self.encoder(obs)
        loss = robot_pc.new_zeros(())
        metrics = {}
        if self.arm_loss_weight > 0:
            condition = torch.cat((robot_pc.flatten(1), object_pc.flatten(1), hand_state.flatten(1)), dim=1)
            arm_loss = F.mse_loss(self.arm_head(condition), obs["joint_state"][:, self.n_obs_steps - 1, :7])
            loss = loss + self.arm_loss_weight * arm_loss
            if log_metrics:
                metrics["arm"] = arm_loss.detach()
        if self.hand_loss_weight > 0:
            condition = torch.cat((robot_pc.flatten(1), object_pc.flatten(1), arm_state.flatten(1)), dim=1)
            hand_loss = F.mse_loss(self.hand_head(condition), obs["joint_state"][:, self.n_obs_steps - 1, 7:19])
            loss = loss + self.hand_loss_weight * hand_loss
            if log_metrics:
                metrics["hand"] = hand_loss.detach()
        if self.contact_loss_weight > 0:
            contact = self.contact_head(
                obs["object_pointcloud"], torch.cat((robot_pc, object_pc), dim=-1),
            )
            contact_loss = F.mse_loss(contact, batch["contact_map"])
            loss = loss + self.contact_loss_weight * contact_loss
            if log_metrics:
                metrics["contact"] = contact_loss.detach()
        return loss, {"loss": loss.detach(), **metrics} if log_metrics else {}


def main(argv=None):
    from dexmani_policy.training.pretrain.obs.common import open_run, train

    with open_run("cordvip", argv) as (cfg, checkpoint, max_updates):
        train(
            cfg, lambda dataset: CordViP(cfg.normalization, n_obs_steps=dataset.obs_horizon, **cfg.model),
            checkpoint=checkpoint, max_updates=max_updates,
        )


if __name__ == "__main__":
    main()
