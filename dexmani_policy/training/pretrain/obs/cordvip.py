"""Train, export and load the CordViP observation encoder."""

from __future__ import annotations

from math import inf
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn import functional as F

from dexmani_policy.common.io import load_checkpoint, module_state, save_checkpoint
from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.observations import CordViPBatch
from dexmani_policy.datasets.variants.cordvip import CordViPDataset
from dexmani_policy.models.layers import build_mlp
from dexmani_policy.models.obs.encoders.cordvip import ARM_DIM, HAND_DIM, CordViPEncoder
from dexmani_policy.training.data import bind_dataset, min_episode_len
from dexmani_policy.training.initialization import initialize_policy
from dexmani_policy.training.trainer import train_precision, train_steps

if TYPE_CHECKING:
    from dexmani_policy.datasets.demo import DemoDataset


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


def export_encoder(model: CordViPPretraining, cfg: dict[str, Any]) -> None:
    windows = cfg["training_windows"]
    save_checkpoint(
        Path(cfg["output_dir"]) / "encoder.pt",
        {
            "encoder_state": {key: value.cpu() for key, value in model.encoder.state_dict().items()},
            "normalizer_state": {key: value.cpu() for key, value in model.normalizer.state_dict().items()},
            "normalization": cfg["normalization"],
            "data_processing": cfg["data_processing"] or {},
            "task_name": cfg["task_name"],
            "episodes": windows["episodes"],
            "annotations": windows.get("annotations", {}),
        },
    )


def train_cordvip(cfg: dict[str, Any], *, checkpoint: dict[str, Any] | None = None) -> None:
    dataset = CordViPDataset(
        cfg["zarr_path"],
        cfg["dataset"],
        min_frames=min_episode_len(cfg),
        contact=cfg["model"]["contact_loss_weight"] > 0,
    )
    bind_dataset(cfg, dataset, resume=checkpoint is not None)
    training = cfg["training"]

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

        names, parameters = zip(*model.named_parameters())
        optimizer = torch.optim.AdamW([{"params": parameters, "param_names": list(names)}], **cfg["optimizer"])

        step = train_steps(cfg, dataset, model, optimizer, checkpoint=checkpoint)
        if step == training["total_steps"]:
            export_encoder(model, cfg)


def initialize_cordvip(cfg: dict[str, Any], dataset: DemoDataset) -> nn.Module:
    source = cfg["initialization"]["encoder"]
    if source is None:
        return initialize_policy(cfg, dataset)
    prior = load_checkpoint(source)
    episodes = prior["episodes"]
    dataset.check_sources(prior["task_name"], (row[0] for row in episodes), episodes=episodes)
    if prior["annotations"] != cfg["training_windows"].get("annotations", {}):
        raise ValueError("CordViP object annotations changed. Use the same Zarr for both stages.")
    processing = cfg["data_processing"] or {}
    inherited = {}
    for key in dataset.sensor_modalities:
        if prior["data_processing"].get(key) != processing.get(key):
            raise ValueError(f"CordViP encoder and policy dataset differ in {key} preprocessing")
        cfg["normalization"][key] = prior["normalization"][key]
        inherited[key] = module_state(prior["normalizer_state"], key)
    model = initialize_policy(cfg, dataset, inherited=inherited)
    model.obs_encoder.load_state_dict(prior["encoder_state"])
    return model
