import copy
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, cast

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from tqdm import tqdm

from dexmani_policy.common.checkpoint import (
    Checkpoint,
    load_checkpoint,
    policy_state_dict,
    save_checkpoint,
)
from dexmani_policy.common.config import positive_int
from dexmani_policy.common.io_util import cleanup_on_exit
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
    close_data_loader,
    epoch_batch_groups,
    record_data_processing,
    record_training_data,
)
from dexmani_policy.training.logging import (
    ExperimentLogger,
    print_param_count,
    print_training_recipe,
    to_log_scalars,
)
from dexmani_policy.training.optimization import (
    backward_microbatches,
    build_optimizer,
    build_scheduler,
    clip_gradients,
    restore_optimizer,
)
from dexmani_policy.training.runtime import training_signals

if TYPE_CHECKING:
    from dexmani_policy.agents.policies.base import Policy


def build_trainer(cfg, *, checkpoint: Checkpoint | None = None) -> "PolicyTrainer":
    cfg = copy.deepcopy(cfg)
    output_dir = normalize_output_dir(cfg)
    policy_class = cast("type[Policy]", hydra.utils.get_class(cfg.agent._target_))
    validate_config(cfg, policy_class)
    dexjoco = issubclass(hydra.utils.get_class(cfg.env_runner._target_), DexJoCoRunner)
    if dexjoco != (cfg.action_key == "action_rotvec"):
        raise ValueError("Only DexJoCo uses action_key='action_rotvec'")
    model_checkpoint = checkpoint
    if checkpoint is None:
        check_fresh_output(output_dir)
        if cfg.initialization.policy is None:
            initialization.resolve_rgb_architecture(cfg.agent, cfg.initialization.get("rgb"))
        else:
            warm_start = Path(cfg.initialization.policy).expanduser().resolve()
            model_checkpoint = load_checkpoint(warm_start)
            warm_config = model_checkpoint.effective_config
            saved_agent = warm_config["agent"]
            if cfg.agent._target_ != saved_agent["_target_"] or cfg.action_key != warm_config["action_key"]:
                raise ValueError("Policy initialization requires the same policy and action semantics")
            if cfg.agent.get("center_rotvec", False) != saved_agent.get("center_rotvec", False):
                raise ValueError("Policy initialization requires the same agent.center_rotvec setting")
            if "codebook" in cfg.initialization:
                if cfg.initialization.codebook is not None:
                    raise ValueError("Omit initialization.codebook when loading the table from initialization.policy")
                with open_dict(cfg.agent):
                    cfg.agent.num_codes = saved_agent["num_codes"]
            cfg.normalization = warm_config["normalization"]
            cfg.initialization.policy = str(warm_start)
            initialization.inherit_rgb_architecture(cfg.agent, saved_agent)
        set_seed(cfg.training.seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = cfg.training.cudnn_benchmark
    dataset, field_dims, data_dt = build_dataset(cfg)
    record_training_data(cfg, dataset.episode_store, dataset.train_mask, dataset.val_mask, dexjoco=dexjoco)
    record_data_processing(cfg, dataset, dexjoco=dexjoco)
    if model_checkpoint is None:
        model = policy_class.build_for_training(cfg, dataset, field_dims)
        model.to(device=cfg.training.device, dtype=torch.float32)
    else:
        saved = model_checkpoint.effective_config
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
        model = hydra.utils.instantiate(cfg.agent, _convert_="all")
        initialization.configure_normalizer(model, cfg, dataset, field_dims)
        if checkpoint is None:
            dataset.validate_training_data()
        model.load_weights(model_checkpoint.model_state, cfg.training.device)
    with open_dict(cfg):
        cfg.control_dt_s = data_dt
    if checkpoint is None:
        with open_dict(cfg):
            cfg.normalization_dims = model.normalization_dims
            cfg.agent.update(model.effective_config)
        OmegaConf.resolve(cfg)
    return PolicyTrainer(cfg, model, dataset, checkpoint=checkpoint)


def run_trainer(trainer: "PolicyTrainer", *, max_updates: int | None = None) -> None:
    with cleanup_on_exit(trainer.close):
        trainer.compile_models()
        trainer.train(max_updates=max_updates)


class PolicyTrainer:
    def __init__(self, cfg, model, dataset, *, checkpoint=None):
        device = torch.device(cfg.training.device)
        self._resume_rng_state = checkpoint.require_rng_state(device.type) if checkpoint is not None else None
        if model.requires_ema_for_loss and not cfg.training.use_ema:
            raise ValueError(f"{type(model).__name__} requires training.use_ema=true")

        self.model = model
        obs_lr = cfg.optimizer.get("obs_lr")
        self.freeze_obs_encoder = (cfg.optimizer.lr if obs_lr is None else obs_lr) == 0
        if self.freeze_obs_encoder:
            model.obs_encoder.requires_grad_(False)
        self._set_training_mode()
        ema_model = None
        ema_updater = None
        if cfg.training.use_ema:
            ema_model = copy.deepcopy(model)
            if checkpoint is not None:
                if checkpoint.ema_model_state is None:
                    raise ValueError("Resume checkpoint is missing EMA state")
                ema_model.load_weights(checkpoint.ema_model_state, device)
            # Bind tensors after checkpoint assignment and device migration.
            ema_updater = hydra.utils.instantiate(cfg.ema, model=model, ema_model=ema_model)

        self.device = device
        self.ema_model, self.ema_updater = ema_model, ema_updater
        self.train_loader = build_train_loader(cfg, dataset)
        self.optimizer = build_optimizer(model, **cfg.optimizer)
        self.cfg = cfg
        self.total_train_steps = cfg.training.loop.total_train_steps
        self.log_interval_steps = cfg.training.loop.log_interval_steps
        self.gradient_accumulation_steps = cfg.training.loop.gradient_accumulation_steps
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
        self.updates_per_epoch = (
            len(self.train_loader) + self.gradient_accumulation_steps - 1
        ) // self.gradient_accumulation_steps
        self.trainable_parameters = [
            param for group in self.optimizer.param_groups for param in group["params"]
        ]
        self.milestone_steps = {
            (pct * self.total_train_steps + 99) // 100 for pct in (20, 40, 60, 80, 100)
        }

        print_param_count(model)
        print_training_recipe(self.cfg, updates_per_epoch=self.updates_per_epoch)
        self.logger = ExperimentLogger(cfg, resume_step=self.global_step if checkpoint is not None else None)
        self.checkpoint_dir = self.logger.output_dir / "checkpoints"

    def _set_training_mode(self):
        self.model.train()
        if self.freeze_obs_encoder:
            self.model.obs_encoder.eval()

    def compile_models(self):
        if self.cfg.training.use_compile:
            mode = self.cfg.training.compile_mode
            self.model.compile_backbone(mode=mode)
            if self.ema_model is not None and self.model.requires_ema_for_loss:
                self.ema_model.compile_backbone(mode=mode)

    def close(self):
        self.logger.close()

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

    def _forward_microbatch(self, microbatch, *, log_metrics: bool):
        batch, loss_options = microbatch
        count = batch["action"].shape[0]
        batch = dict_apply(batch, lambda x: x.to(self.device, non_blocking=True))
        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.use_bfloat16,
        ):
            loss, metrics = self.model(batch, log_metrics=log_metrics, **loss_options)
        return loss, metrics, count

    def _backward_group(self, iterator, group_size, *, log_metrics):
        batches = self.model.training_microbatches(islice(iterator, group_size), self.ema_model)
        return backward_microbatches(
            batches, group_size, self.trainable_parameters, self._forward_microbatch,
            device=self.device, log_metrics=log_metrics,
        )

    def save_checkpoint(self):
        global_step = self.global_step
        checkpoint = Checkpoint(
            global_step=global_step,
            model_state=policy_state_dict(self.model),
            ema_model_state=(
                policy_state_dict(self.ema_model) if self.ema_model is not None else None
            ),
            optimizer_state=self.optimizer.state_dict(),
            scheduler_state=self.scheduler.state_dict(),
            effective_config=cast(dict, OmegaConf.to_container(self.cfg, resolve=True)),
            rng_state=get_rng_state(self.device),
        )
        checkpoint_path = save_checkpoint(
            self.checkpoint_dir / f"step_{global_step:08d}.pt", checkpoint, update_latest=True,
        )
        print(f"Saved {checkpoint_path}")

    def log_step(self, group_metrics, pbar, *, lr, epoch, grad_norm):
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
        self.logger.log(metrics, step=self.global_step)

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
            return
        if self.global_step:
            print(f"Resuming at step {self.global_step}, logical epoch {self.global_step // self.updates_per_epoch}")

        initial_step = self.global_step
        action_group = next(
            group for group in self.optimizer.param_groups
            if any(name.startswith("action_decoder.") for name in group["param_names"])
        )
        self._set_training_mode()
        self.optimizer.zero_grad(set_to_none=True)
        with training_signals() as stop, tqdm(
            initial=self.global_step,
            total=self.total_train_steps,
            desc="Steps",
            position=0,
            mininterval=5.0,
            miniters=1,
        ) as pbar:
            iterator = None
            with (
                cleanup_on_exit(self.model.eval),
                cleanup_on_exit(lambda: close_data_loader(self.train_loader, iterator)),
            ):
                if self._resume_rng_state is not None:
                    set_rng_state(self._resume_rng_state, self.device)
                    self._resume_rng_state = None
                while self.global_step < stop_step:
                    epoch, groups = epoch_batch_groups(
                        self.train_loader, self.global_step, self.updates_per_epoch, self.gradient_accumulation_steps,
                    )
                    iterator = iter(self.train_loader)
                    for group_size in groups:
                        record_group = (
                            self.global_step == initial_step
                            or (self.global_step + 1) % self.log_interval_steps == 0
                            or self.global_step + 1 == stop_step
                        )
                        finite_loss, group_metrics = self._backward_group(iterator, group_size, log_metrics=record_group)
                        lr = action_group["lr"]
                        grad_norm = self.optimizer_step(finite_loss)
                        pbar.update(1)
                        if record_group:
                            self.log_step(group_metrics, pbar, lr=lr, epoch=epoch, grad_norm=grad_norm)

                        should_stop = stop.requested or self.global_step >= stop_step
                        if self.global_step in self.milestone_steps or should_stop:
                            self.save_checkpoint()
                        if should_stop:
                            break
                    if should_stop:
                        break
