# CordViP: xuanxuanzzzii/cordvip@ad6d441abe7b0480cf79b0311db266965c1313b6.

import argparse
from contextlib import closing
from math import inf
from pathlib import Path
from typing import Any, cast

import hydra
import torch
from omegaconf import DictConfig, OmegaConf, open_dict
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dexmani_policy.agents.modules import build_mlp
from dexmani_policy.agents.obs_encoder.interaction.correspondence import (
    ContactCoordinationEncoder,
)
from dexmani_policy.common.checkpoint import (
    Checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from dexmani_policy.common.config import positive_int
from dexmani_policy.common.io_util import atomic_path
from dexmani_policy.common.normalizer import (
    LinearNormalizer,
    normalization_feature_shapes,
)
from dexmani_policy.common.pytorch_util import (
    dict_apply,
    get_rng_state,
    set_rng_state,
    set_seed,
)
from dexmani_policy.training.config import check_fresh_output, load_config
from dexmani_policy.training.data import (
    build_train_loader,
    dataset_observation_processing,
    epoch_batch_groups,
    fit_observation_normalizer,
    record_dataset_path,
    training_windows,
)
from dexmani_policy.training.logging import (
    ExperimentLogger,
    accumulate_metrics,
    to_log_scalars,
)
from dexmani_policy.training.optimization import (
    backward_microbatches,
    build_scheduler,
    clip_gradients,
    restore_optimizer,
)
from dexmani_policy.training.runtime import StopRequest, training_signals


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
        self, normalization, n_obs_steps=4,
        contact_loss_weight=1.0, arm_loss_weight=1.0, hand_loss_weight=1.0,
    ):
        super().__init__()
        weights = (contact_loss_weight, arm_loss_weight, hand_loss_weight)
        if not all(0 <= weight < inf for weight in weights) or not any(weights):
            raise ValueError("Loss weights must be finite, nonnegative, and at least one positive")
        self.encoder = ContactCoordinationEncoder()
        self.normalizer = LinearNormalizer(normalization_feature_shapes(self.encoder.input_dims, normalization))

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


def export_encoder(checkpoint: Checkpoint, output_path: str | Path) -> None:
    cfg = checkpoint.effective_config
    state = checkpoint.model_state
    payload: dict[str, Any] = {
        f"{name}_state": {
            key.removeprefix(f"{name}."): value.detach().cpu()
            for key, value in state.items() if key.startswith(f"{name}.")
        }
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
    payload["train_source_episodes"] = cfg["training_data"]["train_source_episodes"]
    output_path = Path(output_path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(output_path) as temporary:
        torch.save(payload, temporary)


@torch.no_grad()
def evaluate(model: CordViPPretrainModel, dataset, batch_size: int, device: torch.device, *,
             stop: StopRequest) -> dict[str, float] | None:
    if stop.requested:
        return None
    training = model.training
    try:
        model.eval()
        totals: dict[str, torch.Tensor | float] = {}
        # Iterating a DataLoader draws a base seed even for deterministic, single-process validation.
        loader = DataLoader(dataset, batch_size=batch_size, generator=torch.Generator())
        for batch in loader:
            if stop.requested:
                return None
            count = batch["obs"]["joint_state"].shape[0]
            _, metrics = model(dict_apply(batch, lambda x: x.to(device)))
            accumulate_metrics(totals, metrics, weight=count)
        if stop.requested:
            return None
        return to_log_scalars({f"val/{key}": value / len(dataset) for key, value in totals.items()})
    finally:
        model.train(training)


def train(cfg: DictConfig, *, checkpoint: Checkpoint | None = None, max_updates: int | None = None) -> None:
    resume_step = checkpoint.global_step if checkpoint is not None else None
    step = 0 if resume_step is None else resume_step
    if checkpoint is not None and step >= cfg.training.loop.total_train_steps:
        export_encoder(checkpoint, Path(cfg.workspace.output_dir) / "encoder.pt")
        print(f"Exported completed encoder at step {step}")
        return
    device = torch.device(cfg.training.device)
    resume_rng_state = checkpoint.require_rng_state(device.type) if checkpoint is not None else None
    if checkpoint is None:
        check_fresh_output(cfg.workspace.output_dir, "encoder.pt")
    if max_updates is not None:
        positive_int(max_updates, "max_updates")
    log_interval = positive_int(cfg.training.loop.log_interval_steps, "training.loop.log_interval_steps")
    num_epochs = positive_int(cfg.training.num_epochs, "training.num_epochs")
    save_every = positive_int(cfg.training.save_every_epochs, "training.save_every_epochs")
    accumulation = positive_int(
        cfg.training.loop.gradient_accumulation_steps, "training.loop.gradient_accumulation_steps",
    )

    if checkpoint is None:
        set_seed(cfg.training.seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    dataset = hydra.utils.instantiate(cfg.dataset, zarr_path=cfg.zarr_path, _convert_="all")
    record_dataset_path(cfg, dataset.episode_store)
    data_processing = dataset_observation_processing(dataset)
    training_data = {
        "train_source_episodes": sorted(dataset.episode_store.source_groups(dataset.train_mask)),
        "val_source_episodes": sorted(dataset.episode_store.source_groups(dataset.val_mask)),
    }
    windows = training_windows(dataset)
    if checkpoint is not None and windows != checkpoint.effective_config["training_windows"]:
        raise ValueError("CordViP resume training windows differ in source order, episode boundaries or window count")
    if checkpoint is not None and training_data != checkpoint.effective_config["training_data"]:
        raise ValueError("CordViP pretraining source episodes changed on resume")
    if checkpoint is not None and data_processing != checkpoint.effective_config["data_processing"]:
        raise ValueError("Dataset observation processing differs from the saved configuration")
    with open_dict(cfg):
        cfg.data_processing = data_processing
        cfg.training_data = training_data
        cfg.training_windows = windows
    print(f"[Dataset] {dataset.training_summary()}")
    validation = dataset.get_validation_dataset()
    if validation is not None:
        positive_int(cfg.training.val_every_epochs, "training.val_every_epochs")
        print(f"[Dataset] val windows={len(validation):,}")
    loader = build_train_loader(cfg, dataset)
    batches_per_epoch = len(loader)
    model = CordViPPretrainModel(cfg.normalization, n_obs_steps=dataset.obs_horizon, **cfg.model)
    updates_per_epoch = (batches_per_epoch + accumulation - 1) // accumulation
    if checkpoint is not None:
        model.load_state_dict(checkpoint.model_state, strict=True)
        model.normalizer.validate()
    else:
        with open_dict(cfg.training.loop):
            cfg.training.loop.total_train_steps = num_epochs * updates_per_epoch
        fit_observation_normalizer(dataset, model.normalizer, cfg.normalization)
    model.to(device=device, dtype=torch.float32)
    names, parameters = zip(*((name, p) for name, p in model.named_parameters() if p.requires_grad))
    optimizer_options = dict(cfg.optimizer)
    if "betas" in optimizer_options:
        optimizer_options["betas"] = tuple(optimizer_options["betas"])
    optimizer = torch.optim.AdamW(
        [{"params": parameters, "param_names": list(names)}], **optimizer_options,
    )
    total = cfg.training.loop.total_train_steps
    if checkpoint is not None:
        restore_optimizer(optimizer, checkpoint.optimizer_state)
    scheduler = build_scheduler(
        optimizer, cfg.training.lr_scheduler, cfg.training.lr_warmup_steps, total,
        lr_min_ratio=cfg.training.get("lr_min_ratio"),
        state=checkpoint.scheduler_state if checkpoint is not None else None,
    )
    del checkpoint
    stop_step = total if max_updates is None else min(total, step + max_updates)

    def forward(batch, *, log_metrics):
        count = batch["obs"]["joint_state"].shape[0]
        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
        loss, metrics = model(batch, log_metrics=log_metrics)
        return loss, metrics, count

    with closing(ExperimentLogger(cfg, resume_step=resume_step)) as logger:
        print(f"[{type(model).__name__}] samples={len(dataset)}, batches_per_epoch={batches_per_epoch}, "
              f"batch={cfg.dataloader.batch_size}, accumulation={accumulation}, total_updates={total}")
        with training_signals() as stop:
            initial_step = step
            if resume_rng_state is not None:
                set_rng_state(resume_rng_state, device)
            while step < stop_step:
                current_epoch, groups = epoch_batch_groups(loader, step, updates_per_epoch, accumulation)
                iterator = iter(loader)
                for group_size in groups:
                    record = (
                        step == initial_step
                        or (step + 1) % log_interval == 0
                        or step + 1 == stop_step
                    )
                    optimizer.zero_grad(set_to_none=True)
                    finite_loss, group_metrics = backward_microbatches(
                        iterator, group_size, parameters, forward, device=device, log_metrics=record,
                    )
                    clip_gradients(parameters, finite_loss, step=step)
                    lr = optimizer.param_groups[0]["lr"]
                    optimizer.step()
                    scheduler.step()
                    step += 1
                    if record:
                        metrics = {f"train/{key}": value for key, value in group_metrics.items()}
                        metrics.update({"train/lr": lr, "train/epoch": current_epoch})
                        logger.log(to_log_scalars(metrics), step)
                    epoch = step // updates_per_epoch
                    epoch_end = step % updates_per_epoch == 0
                    if validation is not None and epoch_end and epoch % cfg.training.val_every_epochs == 0:
                        val_metrics = evaluate(model, validation, cfg.dataloader.batch_size, device, stop=stop)
                        if val_metrics is not None:
                            logger.log(val_metrics, step)
                    periodic = epoch_end and epoch % save_every == 0
                    should_stop = stop.requested or step >= stop_step
                    if periodic or should_stop:
                        saved = Checkpoint(
                            global_step=step,
                            model_state=model.state_dict(),
                            optimizer_state=optimizer.state_dict(),
                            scheduler_state=scheduler.state_dict(),
                            effective_config=cast(dict, OmegaConf.to_container(cfg, resolve=True)),
                            rng_state=get_rng_state(device),
                        )
                        save_checkpoint(logger.output_dir / "checkpoints/latest.pt", saved)
                        if should_stop:
                            export_encoder(saved, logger.output_dir / "encoder.pt")
                            print(f"[{type(model).__name__}] Saved encoder.pt and checkpoints/latest.pt "
                                  f"at epoch={epoch}, step={step}/{total}")
                            return


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pretrain or export the CordViP observation encoder")
    parser.add_argument("--config", help="Config name or relative path under dexmani_policy/configs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume-from", metavar="RUN_DIR", help="Resume the run's checkpoints/latest.pt")
    mode.add_argument(
        "--export-encoder", nargs=2, metavar=("CHECKPOINT", "OUTPUT"),
        help="Export encoder.pt from a pretraining checkpoint",
    )
    parser.add_argument("--zarr-path", help="Relocate the same training dataset on resume")
    parser.add_argument("--device")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--log-interval", type=int)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("overrides", nargs="*", help="Fresh run overrides, e.g. zarr_path=... workspace.output_dir=...")
    args = parser.parse_intermixed_args(argv)
    if args.export_encoder is not None:
        checkpoint_path, output_path = args.export_encoder
        export_encoder(load_checkpoint(Path(checkpoint_path).expanduser()), output_path)
        return

    resuming = args.resume_from is not None
    if resuming and (args.config is not None or args.overrides):
        parser.error("Resume uses the saved recipe. Use --zarr-path to relocate the dataset")
    if not resuming and args.zarr_path is not None:
        parser.error("For fresh runs use a zarr_path=... override")

    checkpoint = None
    if resuming:
        directory = Path(args.resume_from).expanduser().resolve()
        checkpoint = load_checkpoint(directory / "checkpoints/latest.pt")
        cfg = OmegaConf.create(checkpoint.effective_config)
        if args.zarr_path is not None:
            cfg.zarr_path = args.zarr_path
    else:
        cfg = load_config(args.config or "pretrain/obs/cordvip", args.overrides)
        directory = Path(cfg.workspace.output_dir).expanduser().resolve()
    cfg.workspace.output_dir = str(directory)
    if args.no_wandb:
        with open_dict(cfg):
            cfg.workspace.wandb_enabled = False
    if args.device is not None:
        cfg.training.device = args.device
    if args.num_workers is not None:
        cfg.dataloader.num_workers = args.num_workers
    if args.log_interval is not None:
        cfg.training.loop.log_interval_steps = args.log_interval
    train(cfg, checkpoint=checkpoint, max_updates=args.max_updates)


if __name__ == "__main__":
    main()
