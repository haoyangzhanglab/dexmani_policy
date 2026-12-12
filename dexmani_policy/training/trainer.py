import copy
from contextlib import closing
from math import ceil
from typing import cast

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from tqdm import tqdm

from dexmani_policy.agents.policies.cola_flow import CoLAFlow
from dexmani_policy.common.checkpoint import Checkpoint, save_checkpoint
from dexmani_policy.common.config import instantiate_policy, positive_int
from dexmani_policy.common.pytorch_util import (
    dict_apply,
    get_rng_state,
    set_rng_state,
    set_seed,
)
from dexmani_policy.env_runner.dexjoco_runner import DexJoCoRunner
from dexmani_policy.training import initialization
from dexmani_policy.training.config import (
    check_fresh_output,
    normalize_output_dir,
    validate_config,
)
from dexmani_policy.training.data import (
    build_dataset,
    build_train_loader,
    dataset_observation_processing,
    epoch_batch_groups,
    record_dataset_path,
    training_windows,
)
from dexmani_policy.training.logging import (
    ExperimentLogger,
    print_param_count,
    print_training_recipe,
    to_log_scalars,
)
from dexmani_policy.training.optimization import (
    EMA,
    backward_microbatches,
    build_optimizer,
    build_scheduler,
    clip_gradients,
    restore_optimizer,
)
from dexmani_policy.training.pretrain.action_repr.temporal_vae import CoLAPretrain
from dexmani_policy.training.runtime import training_signals


def build_trainer(cfg, *, checkpoint: Checkpoint | None = None) -> "PolicyTrainer":
    cfg = copy.deepcopy(cfg)
    output_dir = normalize_output_dir(cfg)
    model_checkpoint = checkpoint
    if checkpoint is None:
        check_fresh_output(output_dir)
        if cfg.initialization.policy is not None:
            model_checkpoint = initialization.prepare_warm_start(cfg)
        set_seed(cfg.training.seed)
    policy_class = hydra.utils.get_class(cfg.agent._target_)
    validate_config(cfg, policy_class)
    dexjoco = issubclass(hydra.utils.get_class(cfg.env_runner._target_), DexJoCoRunner)
    if dexjoco != (cfg.action_key == "action_rotvec"):
        raise ValueError("Only DexJoCo uses action_key='action_rotvec'")
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = cfg.training.cudnn_benchmark
    dataset, field_dims, data_dt = build_dataset(cfg)
    print(f"[Dataset] {dataset.training_summary()}")
    record_dataset_path(cfg, dataset.episode_store)
    with open_dict(cfg):
        cfg.data_processing = dataset_observation_processing(dataset, dexjoco=dexjoco)
        cfg.normalization_dims = field_dims
        cfg.control_dt_s = data_dt
        cfg.training_windows = training_windows(dataset, checkpoint=checkpoint)
        if dexjoco:
            train_group = "rand_full" if dataset.episode_store.attrs["randomize"] else "rand_obj"
            if checkpoint is not None and train_group != checkpoint.effective_config["train_group"]:
                raise ValueError("Resume requires the same DexJoCo training randomization")
            cfg.train_group = train_group
    if model_checkpoint is None:
        model = initialization.initialize_fresh_policy(cfg, dataset, policy_class)
    else:
        saved = model_checkpoint.effective_config
        if checkpoint is None and issubclass(policy_class, (CoLAPretrain, CoLAFlow)):
            initialization.inherit_vae_sources(cfg, dataset, saved)
        if field_dims != saved["normalization_dims"]:
            raise ValueError("Checkpoint data/model mismatch: normalization_dims")
        if cfg.data_processing != saved["data_processing"]:
            raise ValueError(
                f"Observation processing mismatch: checkpoint={saved['data_processing']}, "
                f"dataset={cfg.data_processing}"
            )
        if not np.isclose(data_dt, saved["control_dt_s"], rtol=1e-6, atol=1e-9):
            raise ValueError(
                f"Control timestep mismatch: dataset dt={data_dt} s, "
                f"checkpoint control_dt_s={saved['control_dt_s']} s"
            )
        model = instantiate_policy(cfg)
        model.configure_normalizer(field_dims, cfg.normalization)
        model.load_weights(model_checkpoint.model_state, cfg.training.device)
    if checkpoint is None:
        OmegaConf.resolve(cfg)
    return PolicyTrainer(cfg, model, dataset, checkpoint=checkpoint)


class PolicyTrainer:
    def __init__(self, cfg, model, dataset, *, checkpoint=None):
        device = torch.device(cfg.training.device)
        self.resume_rng_state = checkpoint.require_rng_state(device.type) if checkpoint is not None else None
        if model.requires_ema_for_loss and not cfg.training.use_ema:
            raise ValueError(f"{type(model).__name__} requires training.use_ema=true")

        self.model = model
        optimizer_options = dict(cfg.optimizer)
        if optimizer_options.get("obs_lr") is None:
            optimizer_options["obs_lr"] = optimizer_options["lr"]
        self.freeze_obs_encoder = optimizer_options["obs_lr"] == 0
        if self.freeze_obs_encoder:
            model.obs_encoder.requires_grad_(False)
        self.set_training_mode()
        ema_model = None
        ema_updater = None
        if cfg.training.use_ema:
            ema_model = copy.deepcopy(model)
            if checkpoint is not None:
                if checkpoint.ema_model_state is None:
                    raise ValueError("Resume checkpoint is missing EMA state")
                ema_model.load_weights(checkpoint.ema_model_state, device)
            # Bind tensors after checkpoint assignment and device migration.
            ema_updater = EMA(model=model, ema_model=ema_model, **cfg.ema)

        self.device = device
        self.ema_model, self.ema_updater = ema_model, ema_updater
        self.loader = build_train_loader(cfg, dataset)
        self.accumulation = cfg.training.loop.gradient_accumulation_steps
        self.updates_per_epoch = ceil(len(self.loader) / self.accumulation)
        if cfg.training.loop.total_train_steps is None:
            cfg.training.loop.total_train_steps = cfg.training.num_epochs * self.updates_per_epoch
        self.optimizer = build_optimizer(model, **optimizer_options)
        self.cfg = cfg
        self.total_train_steps = cfg.training.loop.total_train_steps
        self.log_interval_steps = cfg.training.loop.log_interval_steps
        self.max_grad_norm = cfg.training.max_grad_norm
        self.use_bfloat16 = cfg.training.use_bfloat16
        self.global_step = 0

        if checkpoint is not None:
            restore_optimizer(self.optimizer, checkpoint.optimizer_state)
            self.global_step = checkpoint.global_step

        self.scheduler = build_scheduler(
            self.optimizer, cfg.training.lr_scheduler, cfg.training.lr_warmup_steps,
            self.total_train_steps, lr_min_ratio=cfg.training.get("lr_min_ratio"),
            state=checkpoint.scheduler_state if checkpoint is not None else None,
        )
        self.trainable_parameters = [
            param for group in self.optimizer.param_groups for param in group["params"]
        ]
        self.save_interval_steps = cfg.training.save_interval_steps

        print_param_count(model)

    def set_training_mode(self):
        self.model.train()
        if self.freeze_obs_encoder:
            self.model.obs_encoder.eval()

    def optimizer_step(self, finite_loss: torch.Tensor) -> torch.Tensor:
        grad_norm = clip_gradients(
            self.trainable_parameters, finite_loss, self.max_grad_norm, step=self.global_step,
        )
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        if self.ema_updater is not None:
            self.ema_updater.step(self.global_step)
        self.global_step += 1
        return grad_norm

    def forward_microbatch(self, batch, *, log_metrics: bool):
        count = self.model.loss_weight(batch)
        batch = dict_apply(batch, lambda x: x.to(self.device, non_blocking=True))
        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.use_bfloat16,
        ):
            loss, metrics = self.model(batch, log_metrics=log_metrics, ema_agent=self.ema_model)
        return loss, metrics, count

    def save_checkpoint(self, output_dir):
        global_step = self.global_step
        checkpoint = Checkpoint(
            global_step=global_step,
            model_state=self.model.state_dict(),
            ema_model_state=self.ema_model.state_dict() if self.ema_model is not None else None,
            optimizer_state=self.optimizer.state_dict(),
            scheduler_state=self.scheduler.state_dict(),
            effective_config=cast(dict, OmegaConf.to_container(self.cfg, resolve=True)),
            rng_state=get_rng_state(self.device),
        )
        checkpoint_path = save_checkpoint(
            output_dir / "checkpoints" / f"step_{global_step:08d}.pt", checkpoint, update_latest=True,
        )
        print(f"Saved {checkpoint_path}")

    def log_step(self, group_metrics, logger, pbar, *, lr, epoch, grad_norm):
        metrics = {
            "train/lr": lr,
            "train/epoch": epoch,
            "train/grad_norm": grad_norm,
        }
        if self.max_grad_norm > 0:
            metrics["train/clip_ratio"] = grad_norm / self.max_grad_norm
        metrics.update({f"train/{key}": value for key, value in group_metrics.items()})
        metrics = to_log_scalars(metrics)
        pbar.set_postfix(
            loss=f"{metrics['train/loss']:.5f}",
            step=f"{self.global_step:,}",
            lr=f"{metrics['train/lr']:.2e}",
            refresh=False,
        )
        logger.log(metrics, step=self.global_step)

    def train(self, *, max_updates: int | None = None) -> None:
        if max_updates is not None:
            positive_int(max_updates, "max_updates")
        torch.set_float32_matmul_precision("highest")

        stop_step = (
            self.total_train_steps
            if max_updates is None
            else min(self.total_train_steps, self.global_step + max_updates)
        )
        if self.global_step >= self.total_train_steps:
            self.model.eval()
            return
        if self.cfg.training.use_compile:
            mode = self.cfg.training.compile_mode
            self.model.compile_backbone(mode=mode)
            if self.model.requires_ema_for_loss:
                self.ema_model.compile_backbone(mode=mode)
        print_training_recipe(self.cfg, updates_per_epoch=self.updates_per_epoch)
        if self.global_step:
            print(f"Resuming at step {self.global_step}, logical epoch {self.global_step // self.updates_per_epoch}")

        initial_step = self.global_step
        self.set_training_mode()
        self.optimizer.zero_grad(set_to_none=True)
        resume_step = initial_step if self.resume_rng_state is not None else None
        with (
            closing(ExperimentLogger(self.cfg, resume_step=resume_step)) as logger,
            training_signals() as stop,
            tqdm(
                initial=initial_step, total=self.total_train_steps, desc="Steps",
                position=0, mininterval=5.0, miniters=1,
            ) as pbar,
        ):
            try:
                if self.resume_rng_state is not None:
                    set_rng_state(self.resume_rng_state, self.device)
                    self.resume_rng_state = None
                while self.global_step < stop_step:
                    epoch, groups = epoch_batch_groups(
                        self.loader, self.global_step, self.updates_per_epoch, self.accumulation,
                    )
                    iterator = iter(self.loader)
                    for group_size in groups:
                        record_group = (
                            self.global_step == initial_step
                            or (self.global_step + 1) % self.log_interval_steps == 0
                            or self.global_step + 1 == stop_step
                        )
                        finite_loss, group_metrics = backward_microbatches(
                            iterator, group_size, self.trainable_parameters, self.forward_microbatch,
                            device=self.device, log_metrics=record_group,
                        )
                        # All policies place action decoder groups first.
                        lr = self.optimizer.param_groups[0]["lr"]
                        grad_norm = self.optimizer_step(finite_loss)
                        pbar.update(1)
                        if record_group:
                            self.log_step(group_metrics, logger, pbar, lr=lr, epoch=epoch, grad_norm=grad_norm)

                        should_stop = stop.requested or self.global_step >= stop_step
                        if should_stop or self.global_step % self.save_interval_steps == 0:
                            self.save_checkpoint(logger.output_dir)
                        if should_stop:
                            return
            finally:
                self.model.eval()
