from math import ceil
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from dexmani_policy.agents.policies.base import instantiate_policy
from dexmani_policy.common.checkpoint import save_checkpoint
from dexmani_policy.common.config import positive_int
from dexmani_policy.common.pytorch_util import (
    dict_apply,
    get_rng_state,
    set_rng_state,
)
from dexmani_policy.env_runner.dexjoco_runner import DexJoCoRunner
from dexmani_policy.training.config import start_run
from dexmani_policy.training.data import build_dataset, build_train_loader
from dexmani_policy.training.initialization import initialize_fresh_policy
from dexmani_policy.training.logging import (
    accumulate_metrics,
    experiment_logger,
    print_param_count,
    to_log_scalars,
)
from dexmani_policy.training.optimization import (
    EMA,
    build_optimizer,
    build_scheduler,
    clip_gradients,
)
from dexmani_policy.training.runtime import training_signals


def build_trainer(cfg, *, checkpoint: dict | None = None) -> "Trainer":
    if checkpoint is None:
        start_run(cfg, cfg.training.seed)

    policy_class = hydra.utils.get_class(cfg.agent._target_)
    dexjoco = issubclass(hydra.utils.get_class(cfg.env_runner._target_), DexJoCoRunner)
    if cfg.action_key not in policy_class.supported_action_keys:
        raise ValueError(f"{policy_class.__name__} does not support {cfg.action_key}")
    if dexjoco != (cfg.action_key == "action_rotvec"):
        raise ValueError("Only DexJoCo uses action_key='action_rotvec'")
    if cfg.agent.get("center_rotvec", False) and not dexjoco:
        raise ValueError("agent.center_rotvec requires action_rotvec")
    if policy_class.requires_ema_for_loss and not cfg.training.use_ema:
        raise ValueError(f"{policy_class.__name__} requires training.use_ema=true")

    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = cfg.training.cudnn_benchmark
    dataset = build_dataset(cfg, resume=checkpoint is not None)
    if checkpoint is None:
        model = initialize_fresh_policy(cfg, dataset, policy_class)
    else:
        model = instantiate_policy(cfg)
        model.load_weights(checkpoint["model_state"], cfg.training.device)

    model.train()
    if cfg.optimizer.get("obs_lr") == 0:
        model.obs_encoder.requires_grad_(False).eval()
    optimizer = build_optimizer(model, **cfg.optimizer)
    return Trainer(cfg, model, dataset, optimizer, checkpoint=checkpoint)


class Trainer:
    """Train over shuffled windows, resuming at optimizer update boundaries."""

    def __init__(self, cfg, model, dataset, optimizer, *, checkpoint=None):
        self.cfg = cfg
        self.output_dir = Path(cfg.workspace.output_dir)
        training = cfg.training
        loop = training.loop
        self.device = torch.device(training.device)
        self.model = model
        self.optimizer = optimizer
        self.parameters = [p for group in optimizer.param_groups for p in group["params"]]
        self.ema = EMA(model, cfg.ema) if training.get("use_ema", False) else None
        self.loss_kwargs = {}
        if self.ema is not None and model.requires_ema_for_loss:
            self.loss_kwargs["ema_decoder"] = self.ema.model.action_decoder
        self.use_bfloat16 = training.get("use_bfloat16", False)
        self.max_grad_norm = training.get("max_grad_norm", 0.0)
        if not 0 <= self.max_grad_norm < float("inf"):
            raise ValueError("training.max_grad_norm must be finite and nonnegative")

        self.val_loader = None
        self.log_interval = positive_int(loop.log_interval_steps, "log_interval_steps")
        self.accumulation = positive_int(loop.gradient_accumulation_steps, "gradient_accumulation_steps")
        self.loader = build_train_loader(cfg, dataset)
        self.batches_per_epoch = len(self.loader)
        self.updates_per_epoch = ceil(self.batches_per_epoch / self.accumulation)
        if "save_interval_steps" in training:
            self.save_interval = positive_int(training.save_interval_steps, "save_interval_steps")
        else:
            self.save_interval = positive_int(training.save_every_epochs, "save_every_epochs") * self.updates_per_epoch
        if loop.total_train_steps is None:
            loop.total_train_steps = training.num_epochs * self.updates_per_epoch
        self.total_train_steps = positive_int(loop.total_train_steps, "total_train_steps")
        if checkpoint is None:
            self.global_step = 0
            self.resume_rng_state = None
        else:
            self.global_step = checkpoint["global_step"]
            self.resume_rng_state = checkpoint["rng_state"]
            # AdamW restores moments by position, even if parameter names changed.
            state = checkpoint["optimizer_state"]
            names = [group["param_names"] for group in optimizer.param_groups]
            if names != [group["param_names"] for group in state["param_groups"]]:
                raise ValueError("Optimizer parameter groups changed")
            optimizer.load_state_dict(state)
            if self.ema is not None:
                self.ema.model.load_state_dict(checkpoint["ema_model_state"])
        self.scheduler = build_scheduler(
            optimizer, training.lr_scheduler, training.lr_warmup_steps, self.total_train_steps,
            global_step=self.global_step, lr_min_ratio=training.get("lr_min_ratio"),
        )
        print_param_count(model)

    def checkpoint(self):
        return {
            "global_step": self.global_step,
            "model_state": self.model.state_dict(),
            "ema_model_state": self.ema.model.state_dict() if self.ema is not None else None,
            "optimizer_state": self.optimizer.state_dict(),
            "effective_config": OmegaConf.to_container(self.cfg, resolve=True),
            "rng_state": get_rng_state(self.device),
        }

    def save(self, *, final):
        path = self.output_dir / "checkpoints" / f"step_{self.global_step:08d}.pt"
        save_checkpoint(path, self.checkpoint(), update_latest=True)
        print(f"Saved {path}")

    @torch.no_grad()
    def validate(self, log, stop):
        self.model.eval()
        totals = {}
        for batch in self.val_loader:
            if stop.signum is not None:
                break
            count = self.model.loss_weight(batch)
            _, metrics = self.model(dict_apply(batch, lambda x: x.to(self.device)))
            accumulate_metrics(totals, metrics, weight=count)
        else:
            n = len(self.val_loader.dataset)
            log(to_log_scalars({f"val/{key}": value / n for key, value in totals.items()}), self.global_step)
        self.model.train()

    def train_step(self, batches, group_size, *, log_metrics):
        totals = {}
        sample_count = 0
        finite = None
        for _ in range(group_size):
            batch = next(batches)
            # HanToken weights by valid targets, other losses by batch size.
            count = self.model.loss_weight(batch) if group_size > 1 else 1
            batch = dict_apply(batch, lambda x: x.to(self.device, non_blocking=True))
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bfloat16):
                loss, metrics = self.model(batch, log_metrics=log_metrics, **self.loss_kwargs)
            del batch
            valid = torch.isfinite(loss.detach())
            finite = valid if finite is None else finite & valid
            if group_size > 1:
                loss = loss * count
                sample_count += count
                accumulate_metrics(totals, metrics, weight=count)
            loss.backward()

        if group_size > 1:
            torch._foreach_div_([p.grad for p in self.parameters if p.grad is not None], sample_count)
            metrics = {key: value / sample_count for key, value in totals.items()}
        grad_norm = clip_gradients(self.parameters, finite, self.max_grad_norm, step=self.global_step + 1)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        if self.ema is not None:
            self.ema.step(self.global_step)
        return metrics, grad_norm

    def train(self, *, max_updates: int | None = None) -> None:
        training = self.cfg.training
        initial = self.global_step
        stop_step = self.total_train_steps
        if max_updates is not None:
            stop_step = min(stop_step, initial + positive_int(max_updates, "max_updates"))
        torch.set_float32_matmul_precision("highest")
        if training.get("use_compile", False):
            self.model.compile_backbone(mode=training.compile_mode)
            if self.model.requires_ema_for_loss:
                self.ema.model.compile_backbone(mode=training.compile_mode)
        print(
            f"[Training] batch={self.loader.batch_size}, accumulation={self.accumulation}, "
            f"updates/epoch={self.updates_per_epoch}, steps={initial}/{self.total_train_steps}"
        )
        with (
            experiment_logger(self.cfg, resume_step=initial) as log,
            training_signals() as stop,
            tqdm(initial=initial, total=self.total_train_steps, desc="Steps", mininterval=5.0, miniters=1) as pbar,
        ):
            if self.resume_rng_state is not None:
                set_rng_state(self.resume_rng_state, self.device)
                self.resume_rng_state = None
            for step in range(initial + 1, stop_step + 1):
                epoch, update = divmod(step - 1, self.updates_per_epoch)
                offset = update * self.accumulation
                if step == initial + 1 or update == 0:
                    self.loader.sampler.set_epoch(epoch, offset * self.loader.batch_size)
                    batches = iter(self.loader)
                # The last accumulation group may be shorter. Never borrow from the next epoch.
                group_size = min(self.accumulation, self.batches_per_epoch - offset)
                record = step in (initial + 1, stop_step) or step % self.log_interval == 0
                lr = self.optimizer.param_groups[0]["lr"]
                metrics, grad_norm = self.train_step(batches, group_size, log_metrics=record)
                self.global_step = step
                pbar.update()
                if record:
                    metrics["grad_norm"] = grad_norm
                    if self.max_grad_norm:
                        metrics["clip_ratio"] = grad_norm / self.max_grad_norm
                    scalars = {"lr": lr, "epoch": float(epoch), **to_log_scalars(metrics)}
                    pbar.set_postfix(loss=f"{scalars['loss']:.5f}", lr=f"{lr:.2e}", refresh=False)
                    log({f"train/{key}": value for key, value in scalars.items()}, step)
                if self.val_loader is not None and step % self.val_interval == 0 and stop.signum is None:
                    self.validate(log, stop)
                done = stop.signum is not None or step == stop_step
                if done or step % self.save_interval == 0:
                    self.save(final=done)
                if done:
                    break
