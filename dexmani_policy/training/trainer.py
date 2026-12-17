"""Policy training and pretraining on shuffled demonstration windows."""

from pathlib import Path

import torch
from tqdm import tqdm

from dexmani_policy.common.io import save_checkpoint
from dexmani_policy.common.runtime import get_rng_state, map_dict, set_rng_state, torch_precision
from dexmani_policy.common.validation import nonnegative_float, positive_int
from dexmani_policy.training.optimization import EMA, build_lr_scheduler, optimizer_step
from dexmani_policy.training.run import accumulate_metrics, mean_metrics, training_run


def training_precision(training):
    """Apply the same cuDNN and matmul settings during initialization and training."""
    cudnn = torch.backends.cudnn
    return torch_precision(
        enabled=cudnn.enabled, benchmark=training.get("cudnn_benchmark", True),
        benchmark_limit=cudnn.benchmark_limit, deterministic=training.get("cudnn_deterministic", False),
        allow_tf32=cudnn.allow_tf32,
    )


class Trainer:
    """Train over shuffled windows, resuming at optimizer update boundaries."""

    def __init__(self, config: dict, model, optimizer, *, checkpoint=None):
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.output_dir = Path(config["workspace"]["output_dir"])
        training = config["training"]
        self.device = torch.device(training["device"])
        self.ema = EMA(model, config["ema"]) if training.get("use_ema", False) else None
        self.teacher = self.ema.model if self.ema is not None and model.requires_ema_for_loss else None
        self.autocast = torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=training.get("use_bfloat16", False),
        )
        self.max_grad_norm = nonnegative_float(training.get("max_grad_norm", 0.0), "training.max_grad_norm")

        if checkpoint is None:
            initial_step, self.resume_rng_state = 0, None
        else:
            initial_step, self.resume_rng_state = checkpoint["global_step"], checkpoint["rng_state"]
            # AdamW restores moments by position. A changed order would silently swap their owners.
            state = checkpoint["optimizer_state"]
            names = [group["param_names"] for group in optimizer.param_groups]
            if names != [group["param_names"] for group in state["param_groups"]]:
                raise ValueError("Optimizer parameter groups changed")
            optimizer.load_state_dict(state)
            if self.ema is not None:
                self.ema.model.load_state_dict(checkpoint["ema_model_state"])
        self.scheduler = build_lr_scheduler(
            optimizer, training["lr_scheduler"], training["lr_warmup_steps"], training["total_steps"],
            global_step=initial_step, lr_min_ratio=training.get("lr_min_ratio"),
        )

    @property
    def global_step(self) -> int:
        """The scheduler advances exactly once per completed optimizer update."""
        return self.scheduler.last_epoch

    def checkpoint(self):
        return {
            "global_step": self.global_step,
            "model_state": self.model.state_dict(),
            "ema_model_state": self.ema.model.state_dict() if self.ema is not None else None,
            "optimizer_state": self.optimizer.state_dict(),
            "effective_config": self.config,
            "rng_state": get_rng_state(self.device),
        }

    def save(self):
        path = self.output_dir / "checkpoints" / f"step_{self.global_step:08d}.pt"
        save_checkpoint(path, self.checkpoint(), alias="latest.pt")
        print(f"Saved {path}")

    def batch_loss(self, batch):
        batch = map_dict(batch, lambda x: x.to(self.device, non_blocking=True))
        if self.teacher is not None:
            return self.model(batch, ema_decoder=self.teacher.action_decoder)
        return self.model(batch)

    @torch.no_grad()
    def validate(self, loader, log, stop_requested):
        self.model.eval()
        totals: dict[str, torch.Tensor] = {}
        total_weight = 0
        for batch in loader:
            if stop_requested():
                break
            loss, metrics = self.batch_loss(batch)
            weight = self.model.loss_weight(batch)
            accumulate_metrics(totals, loss, metrics, weight=weight)
            total_weight += weight
        else:
            means = mean_metrics(totals, total_weight)
            log({f"val/{key}": value for key, value in means.items()}, self.global_step)
        self.model.train()

    def train_step(self, batches, group_size, *, record):
        """Run one optimizer update, including its learning rate and EMA update."""
        totals: dict[str, torch.Tensor] = {}
        total_weight = 0
        finite = None
        for _ in range(group_size):
            batch = next(batches)
            # HanToken weights by valid targets, other losses by batch size.
            weight = self.model.loss_weight(batch) if group_size > 1 else 1
            total_weight += weight
            with self.autocast:
                loss, metrics = self.batch_loss(batch)
            valid = torch.isfinite(loss.detach())
            finite = valid if finite is None else finite & valid
            if record:
                accumulate_metrics(totals, loss, metrics, weight=weight)
            (loss if weight == 1 else loss * weight).backward()

        optimizer_step(
            self.optimizer, self.scheduler, finite, self.max_grad_norm, divisor=total_weight, ema=self.ema,
        )
        return mean_metrics(totals, total_weight) if record else None

    def train(self, loader, *, val_loader=None) -> None:
        training = self.config["training"]
        initial = self.global_step
        total_steps = training["total_steps"]
        log_interval = training["log_interval_steps"]
        save_interval = training.get("save_interval_steps")
        if save_interval is None:
            save_interval = training["save_every_epochs"] * loader.updates_per_epoch
        if val_loader is not None:
            val_interval = training["val_every_epochs"] * loader.updates_per_epoch

        max_updates = self.config.pop("max_updates", None)
        stop_step = total_steps
        if max_updates is not None:
            stop_step = min(total_steps, initial + positive_int(max_updates, "max_updates"))

        compiled = training.get("use_compile", False)
        mark_cudagraph_step = compiled and loader.accumulation > 1
        with (
            training_run(self.config, resume_step=initial) as (log, stop_requested),
            tqdm(initial=initial, total=total_steps, desc="Steps", mininterval=5.0, miniters=1) as pbar,
        ):
            if compiled:
                self.model.compile_backbone(mode=training["compile_mode"])
                if self.teacher is not None:
                    self.teacher.compile_backbone(mode=training["compile_mode"])
            if self.resume_rng_state is not None:
                set_rng_state(self.resume_rng_state, self.device)
                self.resume_rng_state = None
            for step, epoch, batches, group_size in loader.iter_updates(initial, stop_step):
                record = step in (initial + 1, stop_step) or step % log_interval == 0
                lr = self.optimizer.param_groups[0]["lr"]
                if mark_cudagraph_step:
                    # CUDA graphs must not reuse .grad storage between microbatches of the same update.
                    torch.compiler.cudagraph_mark_step_begin()
                metrics = self.train_step(batches, group_size, record=record)
                pbar.update()
                if record:
                    scalars = {"lr": lr, "epoch": float(epoch), **metrics}
                    pbar.set_postfix(loss=f"{metrics['loss']:.5f}", lr=f"{lr:.2e}", refresh=False)
                    log({f"train/{key}": value for key, value in scalars.items()}, step)
                if val_loader is not None and step % val_interval == 0 and not stop_requested():
                    self.validate(val_loader, log, stop_requested)
                done = stop_requested() or step == stop_step
                if done or step % save_interval == 0:
                    self.save()
                if done:
                    break
