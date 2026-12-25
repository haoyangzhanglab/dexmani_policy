"""One full batch per optimizer update for policies, temporal VAEs and encoders."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any

import torch
from tqdm import tqdm

from dexmani_policy.common.io import save_checkpoint
from dexmani_policy.common.runtime import get_rng_state, map_dict, set_rng_state, torch_precision
from dexmani_policy.common.validation import nonnegative_float, positive_int
from dexmani_policy.datasets.loader import full_batches, window_loader
from dexmani_policy.training.optimization import EMA, build_lr_scheduler, optimizer_step
from dexmani_policy.training.run import training_run

if TYPE_CHECKING:
    from dexmani_policy.datasets.windows import EpisodeWindowDataset


def training_precision(training: dict[str, Any]) -> AbstractContextManager[None]:
    """Apply the same cuDNN and matmul settings during initialization and training."""
    cudnn = torch.backends.cudnn
    return torch_precision(
        enabled=cudnn.enabled,
        benchmark=training["cudnn_benchmark"],
        benchmark_limit=cudnn.benchmark_limit,
        deterministic=training["cudnn_deterministic"],
        allow_tf32=cudnn.allow_tf32,
    )


def train_steps(
    cfg: dict[str, Any],
    dataset: EpisodeWindowDataset,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    checkpoint: dict[str, Any] | None = None,
) -> int:
    """Run the remaining optimizer updates and return the last saved step."""
    training = cfg["training"]
    device = torch.device(training["device"])
    per_epoch = full_batches(len(dataset), cfg["dataloader"]["batch_size"])
    if training["total_steps"] is None:
        training["total_steps"] = training["num_epochs"] * per_epoch
    total = positive_int(training["total_steps"], "total_steps")
    save_interval = training.get("save_interval_steps")
    if save_interval is None:
        save_interval = training["save_every_epochs"] * per_epoch
    # A partial run stops early but retains the full learning-rate schedule.
    initial = checkpoint["global_step"] if checkpoint is not None else 0
    limit = cfg.pop("max_updates", None)
    stop = total if limit is None else min(total, initial + positive_int(limit, "max_updates"))
    loader = window_loader(
        dataset, seed=training["seed"], start=initial, stop=stop, per_epoch=per_epoch, **cfg["dataloader"]
    )

    ema = EMA(model, cfg["ema"]) if cfg.get("ema") is not None else None
    if checkpoint is not None:
        # AdamW maps moments by position, so parameter names must match in order.
        state = checkpoint["optimizer_state"]
        names = [group["param_names"] for group in optimizer.param_groups]
        if names != [group["param_names"] for group in state["param_groups"]]:
            raise ValueError("Optimizer parameter groups changed")
        optimizer.load_state_dict(state)
        if ema is not None:
            ema.model.load_state_dict(checkpoint["ema_model_state"])
    teacher = ema.model if ema is not None and model.requires_ema_for_loss else None
    loss_inputs = {"ema_decoder": teacher.action_decoder} if teacher is not None else {}
    scheduler = build_lr_scheduler(optimizer, training, total, initial)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=training["use_bfloat16"])
    max_norm = nonnegative_float(training["max_grad_norm"], "training.max_grad_norm")
    with (
        training_run(cfg, resume_step=initial) as (path, log, stop_signal),
        tqdm(initial=initial, total=total, desc="Steps", mininterval=5.0, miniters=1) as pbar,
    ):
        if mode := training.get("compile_mode"):
            model.compile_backbone(mode=mode)
            if teacher is not None:
                teacher.compile_backbone(mode=mode)
        if checkpoint is not None:
            set_rng_state(checkpoint["rng_state"], device)

        for step, batch in enumerate(loader, start=initial + 1):
            batch = map_dict(batch, lambda x: x.to(device, non_blocking=True))
            with autocast:
                loss, metrics = model(batch, **loss_inputs)
            lr = optimizer_step(optimizer, scheduler, loss, max_norm, ema=ema)
            pbar.update()

            signum = stop_signal()
            done = signum is not None or step == stop
            if done or step == initial + 1 or step % training["log_interval_steps"] == 0:
                # Transfer all detached metrics together only on logging steps.
                metrics["loss"] = loss
                values = torch.stack([v.detach() for v in metrics.values()]).float().tolist()
                scalars = dict(zip(metrics, values), lr=lr, epoch=(step - 1) // per_epoch)
                pbar.set_postfix(loss=f"{scalars['loss']:.5f}", lr=f"{lr:.2e}", refresh=False)
                log(step, scalars)
            if done or step % save_interval == 0:
                save_checkpoint(
                    path,
                    {
                        "global_step": step,
                        "effective_config": cfg,
                        "rng_state": get_rng_state(device),
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "ema_model_state": ema.model.state_dict() if ema is not None else None,
                    },
                )
                print(f"Saved {path} at step {step}")
                # A signal on the final update must still allow the encoder to be exported.
                if signum is not None and step < total:
                    raise SystemExit(128 + signum)
                if done:
                    return step
    raise RuntimeError(f"Window loader ended before update {stop}")
