# CordViP: xuanxuanzzzii/cordvip@ad6d441abe7b0480cf79b0311db266965c1313b6.

import argparse
from math import inf
from pathlib import Path

import torch
from hydra.utils import instantiate
from torch import nn
from torch.nn import functional as F

from dexmani_policy.common.io import load_checkpoint, module_state, save_checkpoint
from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.dataset.loader import SequenceDataLoader
from dexmani_policy.model.layers import build_mlp
from dexmani_policy.model.vision.cordvip_encoder import CordViPEncoder
from dexmani_policy.train import prepare_training
from dexmani_policy.training.trainer import Trainer


class PointContactHead(nn.Module):
    def __init__(self, context_dim: int):
        super().__init__()
        self.point_projection = nn.Linear(3, 128)
        self.context_projection = nn.Linear(context_dim, 128)
        self.score = build_mlp([128, 64, 1], activation=nn.ReLU, normalize=False)

    def forward(self, object_points: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        features = self.point_projection(object_points) + self.context_projection(context).unsqueeze(-2)
        return self.score(F.relu(features)).squeeze(-1)


class CordViPPretrainModel(nn.Module):
    def __init__(
        self, shape_meta, normalization, *, n_obs_steps, contact_loss_weight, arm_loss_weight, hand_loss_weight,
    ):
        super().__init__()
        weights = (contact_loss_weight, arm_loss_weight, hand_loss_weight)
        if not all(0 <= weight < inf for weight in weights) or not any(weights):
            raise ValueError("Loss weights must be finite, nonnegative, and at least one positive")
        self.encoder = CordViPEncoder(n_obs_steps, pc_dim=shape_meta["hand_pointcloud"][-1])
        self.normalizer = LinearNormalizer(shape_meta, normalization)

        robot_dim, object_dim, hand_dim, arm_dim = self.encoder.output_dims
        visual_dim = robot_dim + object_dim

        # The arm and hand heads observe the opposite limb.
        def joint_head(context_dim, output_dim):
            width = n_obs_steps * (visual_dim + context_dim)
            return build_mlp([width, 512, 256, 64, output_dim], activation=nn.ReLU, normalize=False)

        if arm_loss_weight:
            self.arm_head = joint_head(hand_dim, 7)
        if hand_loss_weight:
            self.hand_head = joint_head(arm_dim, 12)
        if contact_loss_weight:
            self.contact_head = PointContactHead(visual_dim)
        self.contact_loss_weight = contact_loss_weight
        self.arm_loss_weight = arm_loss_weight
        self.hand_loss_weight = hand_loss_weight

    def loss_weight(self, batch):
        return len(batch["obs"]["joint_state"])

    def forward(self, batch):
        obs = self.normalizer.normalize(batch["obs"])
        robot_pc, object_pc = self.encoder.encode_points(obs)
        loss = robot_pc.new_zeros(())
        losses = {}
        if self.arm_loss_weight or self.hand_loss_weight:
            joints = obs["joint_state"]
            hand, arm = self.encoder.encode_joints(joints, joint_history_mask=batch["joint_history_mask"])
            # Keep separate flatten views to preserve the order of gradient accumulation.
            if self.arm_loss_weight:
                context = torch.cat((robot_pc.flatten(1), object_pc.flatten(1), hand.flatten(1)), dim=1)
                pred = self.arm_head(context)
                losses["arm"] = F.mse_loss(pred, joints[:, -1, :7])
                loss = loss + self.arm_loss_weight * losses["arm"]
            if self.hand_loss_weight:
                context = torch.cat((robot_pc.flatten(1), object_pc.flatten(1), arm.flatten(1)), dim=1)
                pred = self.hand_head(context)
                losses["hand"] = F.mse_loss(pred, joints[:, -1, 7:])
                loss = loss + self.hand_loss_weight * losses["hand"]
        if self.contact_loss_weight:
            contact = self.contact_head(obs["object_pointcloud"], torch.cat((robot_pc, object_pc), dim=-1))
            losses["contact"] = F.mse_loss(contact, batch["contact_map"])
            loss = loss + self.contact_loss_weight * losses["contact"]
        return loss, losses


def export_encoder(checkpoint: dict, output_path: str | Path) -> None:
    cfg = checkpoint["effective_config"]
    state = checkpoint["model_state"]
    payload = {
        f"{name}_state": {key: value.cpu() for key, value in module_state(state, name).items()}
        for name in ("encoder", "normalizer")
    }
    if not payload["encoder_state"]:
        raise ValueError("Checkpoint has no encoder.* parameters")
    payload["normalization"] = cfg["normalization"]
    payload["data_processing"] = {
        key: value for key, value in (cfg["data_processing"] or {}).items()
        if key in cfg["shape_meta"]
    }
    payload["task_name"] = cfg["task_name"]
    payload["train_episode_ids"] = cfg["training_data"]["train_episode_ids"]
    save_checkpoint(output_path, payload)


class CordViPTrainer(Trainer):
    """Validate by epoch and keep only the latest pretraining checkpoint."""

    def save(self, *, final):
        saved = self.checkpoint()
        save_checkpoint(self.output_dir / "checkpoints/latest.pt", saved)
        if final:
            export_encoder(saved, self.output_dir / "encoder.pt")
            print(f"Saved encoder.pt and checkpoints/latest.pt at step {self.global_step}")


def train_cordvip(cfg, *, checkpoint=None):
    dataset = instantiate(cfg["dataset"], zarr_path=cfg["zarr_path"], _convert_="all")
    loader = prepare_training(cfg, dataset, resume=checkpoint is not None)
    model = CordViPPretrainModel(
        dataset.shape_meta, cfg["normalization"], n_obs_steps=dataset.n_obs_steps, **cfg["model"],
    )
    if checkpoint is None:
        dataset.fit_normalizer(model.normalizer)
    else:
        model.load_state_dict(checkpoint["model_state"], assign=True)
        model.normalizer.validate()
    model.to(device=cfg["training"]["device"], dtype=torch.float32)

    names, parameters = zip(*model.named_parameters())
    options = cfg["optimizer"] | {"betas": tuple(cfg["optimizer"]["betas"])}
    optimizer = torch.optim.AdamW([{"params": parameters, "param_names": list(names)}], **options)

    val_loader = None
    validation = dataset.get_validation_dataset()
    if validation is not None:
        val_loader = SequenceDataLoader(
            validation, seed=cfg["training"]["seed"], batch_size=cfg["dataloader"]["batch_size"], shuffle=False,
        )
        print(f"[Dataset] val windows={len(validation):,}")
    CordViPTrainer(cfg, model, loader, optimizer, checkpoint=checkpoint, val_loader=val_loader).train()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export a pretrained CordViP observation encoder")
    parser.add_argument("--export-encoder", nargs=2, required=True, metavar=("CHECKPOINT", "OUTPUT"))
    checkpoint, output = parser.parse_args(argv).export_encoder
    export_encoder(load_checkpoint(checkpoint), output)


if __name__ == "__main__":
    main()
