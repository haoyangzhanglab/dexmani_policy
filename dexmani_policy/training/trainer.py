"""One full batch per optimizer update for policies, temporal VAEs and encoders."""

from pathlib import Path

import torch
from tqdm import tqdm

from dexmani_policy.common.io import save_checkpoint
from dexmani_policy.common.runtime import get_rng_state, map_dict, set_rng_state, torch_precision
from dexmani_policy.common.validation import nonnegative_float, positive_int
from dexmani_policy.datasets.loader import full_batches, window_loader
from dexmani_policy.training.optimization import EMA, build_lr_scheduler, optimizer_step
from dexmani_policy.training.run import training_run


def training_precision(training):
    """Apply the same cuDNN and matmul settings during initialization and training."""
    cudnn = torch.backends.cudnn
    return torch_precision(
        enabled=cudnn.enabled, benchmark=training.get("cudnn_benchmark", True),
        benchmark_limit=cudnn.benchmark_limit, deterministic=training.get("cudnn_deterministic", False),
        allow_tf32=cudnn.allow_tf32,
    )


def restore_optimizer(optimizer, ema, checkpoint):
    # AdamW restores moments by position. A changed order would silently swap their owners.
    state = checkpoint["optimizer_state"]
    names = [group["param_names"] for group in optimizer.param_groups]
    if names != [group["param_names"] for group in state["param_groups"]]:
        raise ValueError("Optimizer parameter groups changed")
    optimizer.load_state_dict(state)
    if ema is not None:
        ema.model.load_state_dict(checkpoint["ema_model_state"])


def train_steps(cfg, dataset, model, optimizer, *, checkpoint=None):
    training = cfg["training"]
    device = torch.device(training["device"])
    per_epoch = full_batches(len(dataset), cfg["dataloader"]["batch_size"])
    if training["total_steps"] is None:
        training["total_steps"] = training["num_epochs"] * per_epoch
    total = positive_int(training["total_steps"], "total_steps")
    save_interval = training.get("save_interval_steps")
    if save_interval is None:
        save_interval = training["save_every_epochs"] * per_epoch
    initial = checkpoint["global_step"] if checkpoint is not None else 0
    limit = cfg.pop("max_updates", None)
    stop = total if limit is None else min(total, initial + positive_int(limit, "max_updates"))
    loader = window_loader(
        dataset, seed=training["seed"], start=initial, stop=stop, per_epoch=per_epoch, **cfg["dataloader"],
    )

    ema = EMA(model, cfg["ema"]) if cfg.get("ema") is not None else None
    teacher = ema.model if ema is not None and model.requires_ema_for_loss else None
    loss_inputs = {"ema_decoder": teacher.action_decoder} if teacher is not None else {}
    if checkpoint is not None:
        restore_optimizer(optimizer, ema, checkpoint)
    scheduler = build_lr_scheduler(optimizer, training, total, initial)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=training.get("use_bfloat16", False))
    max_norm = nonnegative_float(training.get("max_grad_norm", 0.0), "training.max_grad_norm")
    path = Path(cfg["output_dir"]) / "checkpoints/latest.pt"

    with (
        training_run(cfg, resume_step=initial) as (log, stop_signal),
        tqdm(initial=initial, total=total, desc="Steps", mininterval=5.0, miniters=1) as pbar,
    ):
        if mode := training.get("compile_mode"):
            model.compile_backbone(mode=mode)
            if teacher is not None:
                teacher.compile_backbone(mode=mode)
        if checkpoint is not None:
            set_rng_state(checkpoint["rng_state"], device)

        for step, batch in enumerate(loader, start=initial + 1):
            lr = optimizer.param_groups[0]["lr"]
            batch = map_dict(batch, lambda x: x.to(device, non_blocking=True))
            with autocast:
                loss, metrics = model(batch, **loss_inputs)
            loss.backward()
            optimizer_step(optimizer, scheduler, loss, max_norm, ema=ema)
            pbar.update()

            signum = stop_signal()
            done = signum is not None or step == stop
            if done or step == initial + 1 or step % training["log_interval_steps"] == 0:
                # Transfer all detached metrics together only on logging steps.
                metrics = {**metrics, "loss": loss}
                values = torch.stack([v.detach() for v in metrics.values()]).float().tolist()
                scalars = dict(zip(metrics, values), lr=lr, epoch=(step - 1) // per_epoch)
                pbar.set_postfix(loss=f"{scalars['loss']:.5f}", lr=f"{lr:.2e}", refresh=False)
                log({f"train/{key}": value for key, value in scalars.items()}, step)
            if done or step % save_interval == 0:
                saved = {
                    "global_step": step, "effective_config": cfg, "rng_state": get_rng_state(device),
                    "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "ema_model_state": ema.model.state_dict() if ema is not None else None,
                }
                save_checkpoint(path, saved)
                print(f"Saved {path} at step {step}")
                # A signal on the final update must still allow the encoder to be exported.
                if signum is not None and step < total:
                    raise SystemExit(128 + signum)
                if done:
                    return saved
