# CordViP: xuanxuanzzzii/cordvip@ad6d441abe7b0480cf79b0311db266965c1313b6.

import argparse
from math import inf
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from dexmani_policy.agents.encoders.cordvip import ContactCoordinationEncoder
from dexmani_policy.agents.layers import build_mlp
from dexmani_policy.common.io import load_checkpoint, module_state, save_checkpoint
from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.datasets.loader import WindowLoader
from dexmani_policy.training.config import load_config
from dexmani_policy.training.data import prepare_training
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
        self, normalization, *, n_obs_steps, contact_loss_weight, arm_loss_weight, hand_loss_weight,
    ):
        super().__init__()
        weights = (contact_loss_weight, arm_loss_weight, hand_loss_weight)
        if not all(0 <= weight < inf for weight in weights) or not any(weights):
            raise ValueError("Loss weights must be finite, nonnegative, and at least one positive")
        self.encoder = ContactCoordinationEncoder()
        self.normalizer = LinearNormalizer(self.encoder.input_dims, normalization)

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

    def forward(self, batch, *, log_metrics=True):
        obs = {
            key: self.normalizer[key].normalize(value) if key in self.normalizer.fields else value
            for key, value in batch["obs"].items()
        }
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
        losses["loss"] = loss
        return loss, {key: value.detach() for key, value in losses.items()} if log_metrics else {}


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
        if key in ContactCoordinationEncoder.input_dims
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


def build_cordvip_trainer(cfg, *, checkpoint=None) -> CordViPTrainer:
    cfg, loader = prepare_training(cfg, "encoder.pt", resume=checkpoint is not None)
    dataset = loader.dataset
    model = CordViPPretrainModel(cfg["normalization"], n_obs_steps=dataset.obs_horizon, **cfg["model"])
    if checkpoint is None:
        dataset.fit_normalizer(model.normalizer)
    else:
        model.load_state_dict(checkpoint["model_state"])
        model.normalizer.validate()
    model.to(device=cfg["training"]["device"], dtype=torch.float32)

    names, parameters = zip(*model.named_parameters())
    options = cfg["optimizer"] | {"betas": tuple(cfg["optimizer"]["betas"])}
    optimizer = torch.optim.AdamW([{"params": parameters, "param_names": list(names)}], **options)

    val_loader = None
    validation = dataset.get_validation_dataset()
    if validation is not None:
        val_loader = WindowLoader(
            validation, seed=cfg["training"]["seed"], batch_size=cfg["dataloader"]["batch_size"], shuffle=False,
        )
        print(f"[Dataset] val windows={len(validation):,}")
    return CordViPTrainer(cfg, model, loader, optimizer, checkpoint=checkpoint, val_loader=val_loader)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pretrain or export the CordViP observation encoder")
    parser.add_argument("--config", default="pretrain/obs/cordvip")
    parser.add_argument("--export-encoder", nargs=2, metavar=("CHECKPOINT", "OUTPUT"))
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. training.device=cpu")
    args = parser.parse_args(argv)
    if args.export_encoder is not None:
        checkpoint_path, output_path = args.export_encoder
        export_encoder(load_checkpoint(checkpoint_path), output_path)
        return

    cfg = load_config(args.config, args.overrides)
    build_cordvip_trainer(cfg).train()


if __name__ == "__main__":
    main()
