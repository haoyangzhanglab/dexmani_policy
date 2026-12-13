# CordViP: xuanxuanzzzii/cordvip@ad6d441abe7b0480cf79b0311db266965c1313b6.

import argparse
from math import inf
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dexmani_policy.agents.modules import build_mlp
from dexmani_policy.agents.obs_encoder.interaction.correspondence import (
    ContactCoordinationEncoder,
)
from dexmani_policy.common.checkpoint import (
    load_checkpoint,
    module_state,
    save_checkpoint,
)
from dexmani_policy.common.config import positive_int
from dexmani_policy.common.io_util import atomic_path
from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.training.config import load_config, start_run
from dexmani_policy.training.data import (
    fit_normalizer,
    record_dataset,
    split_sources,
)
from dexmani_policy.training.trainer import Trainer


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

    def loss_weight(self, batch):
        return len(batch["obs"]["joint_state"])

    def forward(self, batch, *, log_metrics=True):
        obs = {
            key: self.normalizer[key].normalize(value) if key in self.normalizer.fields else value
            for key, value in batch["obs"].items()
        }
        robot_pc, object_pc = self.encoder.encode_points(obs)
        if self.arm_loss_weight or self.hand_loss_weight:
            hand_state, arm_state = self.encoder.encode_joints(
                obs["joint_state"], joint_history_mask=batch["joint_history_mask"],
            )
        loss = robot_pc.new_zeros(())
        metrics = {}
        if self.arm_loss_weight > 0:
            condition = torch.cat((robot_pc.flatten(1), object_pc.flatten(1), hand_state.flatten(1)), dim=1)
            arm_loss = F.mse_loss(self.arm_head(condition), obs["joint_state"][:, -1, :7])
            loss = loss + self.arm_loss_weight * arm_loss
            if log_metrics:
                metrics["arm"] = arm_loss.detach()
        if self.hand_loss_weight > 0:
            condition = torch.cat((robot_pc.flatten(1), object_pc.flatten(1), arm_state.flatten(1)), dim=1)
            hand_loss = F.mse_loss(self.hand_head(condition), obs["joint_state"][:, -1, 7:19])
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
    output_path = Path(output_path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(output_path) as temporary:
        torch.save(payload, temporary)


class CordViPTrainer(Trainer):
    """Validate by epoch and keep only the latest pretraining checkpoint."""

    def __init__(self, cfg, model, dataset, *, checkpoint):
        names, parameters = zip(*model.named_parameters())
        options = dict(cfg.optimizer, betas=tuple(cfg.optimizer.betas))
        optimizer = torch.optim.AdamW([{"params": parameters, "param_names": list(names)}], **options)
        super().__init__(cfg, model, dataset, optimizer, checkpoint=checkpoint)
        validation = dataset.get_validation_dataset()
        if validation is not None:
            self.val_interval = positive_int(cfg.training.val_every_epochs, "val_every_epochs") * self.updates_per_epoch
            # Keep validation iterator creation independent of the training RNG.
            self.val_loader = DataLoader(validation, batch_size=self.loader.batch_size, generator=torch.Generator())
            print(f"[Dataset] val windows={len(validation):,}")

    def save(self, *, final):
        saved = self.checkpoint()
        save_checkpoint(self.output_dir / "checkpoints/latest.pt", saved)
        if final:
            export_encoder(saved, self.output_dir / "encoder.pt")
            print(f"Saved encoder.pt and checkpoints/latest.pt at step {self.global_step}")


def build_cordvip_trainer(cfg: DictConfig, *, checkpoint=None) -> CordViPTrainer:
    if checkpoint is None:
        start_run(cfg, cfg.training.seed, "encoder.pt")

    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    dataset = hydra.utils.instantiate(cfg.dataset, zarr_path=cfg.zarr_path, _convert_="all")
    record_dataset(
        cfg, dataset, resume=checkpoint is not None,
        training_data=split_sources(dataset.episode_store, dataset.train_mask, dataset.val_mask),
    )

    model = CordViPPretrainModel(cfg.normalization, n_obs_steps=dataset.obs_horizon, **cfg.model)
    if checkpoint is None:
        fit_normalizer(dataset, model.normalizer, cfg.normalization)
    else:
        model.load_state_dict(checkpoint["model_state"])
        model.normalizer.validate()
    model.to(device=cfg.training.device, dtype=torch.float32)
    return CordViPTrainer(cfg, model, dataset, checkpoint=checkpoint)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pretrain or export the CordViP observation encoder")
    parser.add_argument("--config", default="pretrain/obs/cordvip")
    parser.add_argument("--export-encoder", nargs=2, metavar=("CHECKPOINT", "OUTPUT"))
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. training.device=cpu")
    args = parser.parse_args(argv)
    if args.export_encoder is not None:
        checkpoint_path, output_path = args.export_encoder
        export_encoder(load_checkpoint(Path(checkpoint_path).expanduser()), output_path)
        return

    cfg = load_config(args.config, args.overrides)
    build_cordvip_trainer(cfg).train()


if __name__ == "__main__":
    main()
