"""Policy training and pretraining on shuffled demonstration windows."""

from pathlib import Path

import torch
from tqdm import tqdm

from dexmani_policy.common.io import save_checkpoint
from dexmani_policy.common.runtime import get_rng_state, map_dict, set_rng_state
from dexmani_policy.common.validation import nonnegative_float, positive_int
from dexmani_policy.training.optimization import EMA, build_lr_scheduler, optimizer_step
from dexmani_policy.training.run import accumulate_metrics, to_log_scalars, training_run


class Trainer:
    """Train over shuffled windows, resuming at optimizer update boundaries."""

    def __init__(self, config: dict, model, loader, optimizer, *, checkpoint=None, val_loader=None):
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.loader = loader
        self.val_loader = val_loader
        self.output_dir = Path(config["workspace"]["output_dir"])
        training = config["training"]
        self.device = torch.device(training["device"])
        self.ema = EMA(model, config["ema"]) if training.get("use_ema", False) else None
        self.loss_kwargs = {}
        if self.ema is not None and model.requires_ema_for_loss:
            self.loss_kwargs["ema_model"] = self.ema.model
        self.autocast = torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=training.get("use_bfloat16", False),
        )
        self.max_grad_norm = nonnegative_float(training.get("max_grad_norm", 0.0), "training.max_grad_norm")

        initial_step = 0
        self.resume_rng_state = None
        if checkpoint is not None:
            initial_step = checkpoint["global_step"]
            self.resume_rng_state = checkpoint["rng_state"]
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

    def save(self, *, final):
        path = self.output_dir / "checkpoints" / f"step_{self.global_step:08d}.pt"
        save_checkpoint(path, self.checkpoint(), update_latest=True)
        print(f"Saved {path}")

    def batch_to_device(self, batch):
        return map_dict(batch, lambda x: x.to(self.device, non_blocking=True))

    @torch.no_grad()
    def validate(self, log, stop_requested):
        self.model.eval()
        totals: dict[str, torch.Tensor] = {}
        for batch in self.val_loader:
            if stop_requested():
                break
            count = self.model.loss_weight(batch)
            loss, metrics = self.model(self.batch_to_device(batch))
            metrics["loss"] = loss
            accumulate_metrics(totals, metrics, weight=count)
        else:
            n = len(self.val_loader.dataset)
            log(to_log_scalars({f"val/{key}": value / n for key, value in totals.items()}), self.global_step)
        self.model.train()

    def train_step(self, batches, group_size, *, record):
        """Run one optimizer update, including its learning rate and EMA update."""
        accumulate = group_size > 1
        totals: dict[str, torch.Tensor] = {}
        total_weight = 0
        finite = None
        for _ in range(group_size):
            batch = next(batches)
            # HanToken weights by valid targets, other losses by batch size.
            weight = self.model.loss_weight(batch) if accumulate else 1
            total_weight += weight
            batch = self.batch_to_device(batch)
            with self.autocast:
                loss, metrics = self.model(batch, **self.loss_kwargs)
            del batch
            value = loss.detach()
            valid = torch.isfinite(value)
            finite = valid if finite is None else finite & valid
            if record:
                metrics = {key: term.detach() for key, term in metrics.items()}
                metrics["loss"] = value
                if accumulate:
                    accumulate_metrics(totals, metrics, weight=weight)
            (loss * weight if accumulate else loss).backward()

        optimizer_step(
            self.optimizer, self.scheduler, finite, self.max_grad_norm, divisor=total_weight, ema=self.ema,
        )
        if totals:
            return {key: value / total_weight for key, value in totals.items()}
        return metrics if record else {}

    def train(self) -> None:
        training = self.config["training"]
        loader = self.loader
        initial = self.global_step
        total_steps = training["total_steps"]
        log_interval = training["log_interval_steps"]
        save_interval = training.get("save_interval_steps")
        if save_interval is None:
            save_interval = training["save_every_epochs"] * loader.updates_per_epoch
        if self.val_loader is not None:
            val_interval = training["val_every_epochs"] * loader.updates_per_epoch

        max_updates = self.config.pop("max_updates", None)
        stop_step = total_steps
        if max_updates is not None:
            stop_step = min(total_steps, initial + positive_int(max_updates, "max_updates"))

        torch.set_float32_matmul_precision("highest")
        compiled = training.get("use_compile", False)
        if compiled:
            self.model.compile_backbone(mode=training["compile_mode"])
            if self.ema is not None and self.model.requires_ema_for_loss:
                self.ema.model.compile_backbone(mode=training["compile_mode"])
        print(
            f"[{type(self.model).__name__}] batch={self.config['dataloader']['batch_size']}, "
            f"accumulation={loader.accumulation}, updates/epoch={loader.updates_per_epoch}"
        )
        with (
            training_run(self.config, resume_step=initial) as (log, stop_requested),
            tqdm(initial=initial, total=total_steps, desc="Steps", mininterval=5.0, miniters=1) as pbar,
        ):
            if self.resume_rng_state is not None:
                set_rng_state(self.resume_rng_state, self.device)
                self.resume_rng_state = None
            for step, epoch, batches, group_size in loader.iter_updates(initial, stop_step):
                record = step in (initial + 1, stop_step) or step % log_interval == 0
                lr = self.optimizer.param_groups[0]["lr"]
                if compiled and loader.accumulation > 1:
                    # CUDA graphs must not reuse .grad storage between microbatches of the same update.
                    torch.compiler.cudagraph_mark_step_begin()
                metrics = self.train_step(batches, group_size, record=record)
                pbar.update()
                if record:
                    scalars = {"lr": lr, "epoch": float(epoch), **to_log_scalars(metrics)}
                    pbar.set_postfix(loss=f"{scalars['loss']:.5f}", lr=f"{lr:.2e}", refresh=False)
                    log({f"train/{key}": value for key, value in scalars.items()}, step)
                if self.val_loader is not None and step % val_interval == 0 and not stop_requested():
                    self.validate(log, stop_requested)
                done = stop_requested() or step == stop_step
                if done or step % save_interval == 0:
                    self.save(final=done)
                if done:
                    break
