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
from dexmani_policy.training.run import open_run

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
    updates_per_epoch = steps_per_epoch(len(dataset), cfg["dataloader"]["batch_size"])

    # Resolve epoch-based pretraining schedules once. Checkpoints use optimizer steps.
    if "num_epochs" in training:
        training["total_steps"] = training.pop("num_epochs") * updates_per_epoch
    if "save_every_epochs" in training:
        training["save_interval_steps"] = training.pop("save_every_epochs") * updates_per_epoch
    total_steps = training["total_steps"]

    # A partial run stops early but retains the full learning-rate schedule.
    completed_steps = checkpoint["global_step"] if checkpoint is not None else 0
    max_updates = cfg.pop("max_updates", None)
    stop_step = (
        total_steps
        if max_updates is None
        else min(total_steps, completed_steps + positive_int(max_updates, "max_updates"))
    )
    loader = build_dataloader(
        dataset,
        seed=training["seed"],
        start=completed_steps,
        stop=stop_step,
        per_epoch=updates_per_epoch,
        **cfg["dataloader"],
    )

    # AdamW restores moments by position. Record the order for every resumable model.
    remaining = {param: name for name, param in model.named_parameters() if param.requires_grad}
    for group in optimizer.param_groups:
        group["param_names"] = [remaining.pop(param) for param in group["params"]]
    if remaining:
        raise ValueError(f"Trainable parameters missing from optimizer: {list(remaining.values())}")

    if checkpoint is not None:
        optimizer_state = checkpoint["optimizer_state"]
        param_names = [group["param_names"] for group in optimizer.param_groups]
        if param_names != [group["param_names"] for group in optimizer_state["param_groups"]]:
            raise ValueError("Optimizer parameter groups changed")
        optimizer.load_state_dict(optimizer_state)
        if ema is not None:
            ema.model.load_state_dict(checkpoint["ema_model_state"])
        set_rng_state(checkpoint["rng_state"], device)

    scheduler = build_lr_scheduler(optimizer, training, total_steps, completed_steps)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=training["use_bfloat16"])
    max_norm = nonnegative_float(training["max_grad_norm"], "training.max_grad_norm")

    with (
        open_run(cfg, resume_step=completed_steps) as run,
        tqdm(initial=completed_steps, total=total_steps, desc="Steps", mininterval=5.0, miniters=1) as pbar,
    ):
        for step, batch in zip(range(completed_steps + 1, stop_step + 1), loader, strict=True):
            batch = map_dict(batch, lambda x: x.to(device, non_blocking=True))
            with autocast:
                loss, metrics = model(batch, **loss_inputs)
            lr = optimizer_step(optimizer, scheduler, loss, max_norm, ema=ema)
            pbar.update()

            done = step == stop_step or run.signum is not None
            if done or step == 1 or step % training["log_interval_steps"] == 0:
                # Transfer all detached metrics together only on logging steps.
                metrics["loss"] = loss
                values = torch.stack([v.detach() for v in metrics.values()]).float().tolist()
                scalars = dict(zip(metrics, values), lr=lr, epoch=(step - 1) // updates_per_epoch)
                pbar.set_postfix(loss=f"{scalars['loss']:.5f}", lr=f"{lr:.2e}", refresh=False)
                run.log(step, scalars)

            if done or step % training["save_interval_steps"] == 0:
                run.save(step, model, optimizer, ema)
                # A signal on the final update must still allow the encoder to be exported.
                if run.signum is not None and step < total_steps:
                    raise SystemExit(128 + run.signum)

    return stop_step
