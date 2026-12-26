"""One full batch per optimizer update for policies, temporal VAEs and encoders."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any

import torch
from tqdm import tqdm

from dexmani_policy.common.runtime import map_dict, set_rng_state, torch_precision
from dexmani_policy.common.validation import nonnegative_float, positive_int
from dexmani_policy.datasets.loader import build_dataloader, steps_per_epoch
from dexmani_policy.training.optim import EMA, build_lr_scheduler, optimizer_step
from dexmani_policy.training.run import open_run, save_train_state

if TYPE_CHECKING:
    from dexmani_policy.datasets.sequence import SequenceDataset


def train_precision(training: dict[str, Any]) -> AbstractContextManager[None]:
    """Apply the same cuDNN and matmul settings during initialization and training."""
    cudnn = torch.backends.cudnn
    return torch_precision(
        enabled=cudnn.enabled,
        benchmark=training["cudnn_benchmark"],
        benchmark_limit=cudnn.benchmark_limit,
        deterministic=training["cudnn_deterministic"],
        allow_tf32=cudnn.allow_tf32,
    )


def restore_optim_and_ema(optimizer: torch.optim.Optimizer, ema: EMA | None, checkpoint: dict[str, Any]) -> None:
    """Check parameter order before restoring AdamW moments and the optional EMA teacher."""
    state = checkpoint["optimizer_state"]
    names = [group["param_names"] for group in optimizer.param_groups]
    if names != [group["param_names"] for group in state["param_groups"]]:
        raise ValueError("Optimizer parameter groups changed")
    optimizer.load_state_dict(state)
    if ema is not None:
        ema.model.load_state_dict(checkpoint["ema_model_state"])


def train_steps(
    cfg: dict[str, Any],
    dataset: SequenceDataset[Any],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    checkpoint: dict[str, Any] | None = None,
    ema: EMA | None = None,
    **loss_inputs: torch.nn.Module,
) -> int:
    """Run the remaining optimizer updates and return the last saved step."""
    training = cfg["training"]
    device = torch.device(training["device"])
    per_epoch = steps_per_epoch(len(dataset), cfg["dataloader"]["batch_size"])
    # Resolve epoch-based pretraining schedules once. Checkpoints use optimizer steps.
    if "num_epochs" in training:
        training["total_steps"] = training.pop("num_epochs") * per_epoch
    if "save_every_epochs" in training:
        training["save_interval_steps"] = training.pop("save_every_epochs") * per_epoch
    total = training["total_steps"]
    save_interval = training["save_interval_steps"]
    # A partial run stops early but retains the full learning-rate schedule.
    initial = checkpoint["global_step"] if checkpoint is not None else 0
    limit = cfg.pop("max_updates", None)
    stop = total if limit is None else min(total, initial + positive_int(limit, "max_updates"))
    loader = build_dataloader(
        dataset, seed=training["seed"], start=initial, stop=stop, per_epoch=per_epoch, **cfg["dataloader"]
    )

    if checkpoint is not None:
        restore_optim_and_ema(optimizer, ema, checkpoint)
    scheduler = build_lr_scheduler(optimizer, training, total, initial)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=training["use_bfloat16"])
    max_norm = nonnegative_float(training["max_grad_norm"], "training.max_grad_norm")
    with (
        open_run(cfg, resume_step=initial) as (path, log, stop_signal),
        tqdm(initial=initial, total=total, desc="Steps", mininterval=5.0, miniters=1) as pbar,
    ):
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
                save_train_state(path, cfg, step, model, optimizer, ema)
                print(f"Saved {path} at step {step}")
                # A signal on the final update must still allow the encoder to be exported.
                if signum is not None and step < total:
                    raise SystemExit(128 + signum)
                if done:
                    return step
    raise RuntimeError(f"Window loader ended before update {stop}")
