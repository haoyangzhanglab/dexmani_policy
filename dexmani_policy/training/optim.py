"""AdamW parameter groups, cosine scheduling and optimizer updates."""

from __future__ import annotations

from itertools import chain
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch.nn.modules.conv import _ConvNd

from dexmani_policy.common.validation import nonnegative_float

if TYPE_CHECKING:
    from dexmani_policy.training.ema import EMA


def adamw_groups(module: nn.Module, lr: float, weight_decay: float, *, decay_all: bool) -> list[dict[str, Any]]:
    """Keep registration order for full decay and name order for split AdamW groups."""
    parameters = ((name, p) for name, p in module.named_parameters() if p.requires_grad)
    if decay_all:
        return [{"params": [p for _, p in parameters], "lr": lr, "weight_decay": weight_decay}]

    modules = dict(module.named_modules())
    decay_layers = (nn.Linear, _ConvNd, nn.MultiheadAttention)
    decay, no_decay = [], []
    for name, param in sorted(parameters):
        module_name, _, param_name = name.rpartition(".")
        if param_name.endswith("weight") and isinstance(modules[module_name], decay_layers):
            decay.append(param)
        else:
            no_decay.append(param)

    return [
        {"params": decay, "lr": lr, "weight_decay": weight_decay},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0},
    ]


def build_optimizer(model: nn.Module, *, obs_lr: float | None = None, **adamw: Any) -> torch.optim.AdamW:
    """Optimize the action decoder and optionally fine-tune the observation encoder."""
    groups = adamw_groups(
        model.action_decoder,
        lr=adamw["lr"],
        weight_decay=adamw["weight_decay"],
        decay_all=model.decay_all_decoder_params,
    )

    if obs_lr is not None:
        obs_weight_decay = adamw.pop("obs_weight_decay")
        if nonnegative_float(obs_lr, "optimizer.obs_lr") > 0:
            groups += adamw_groups(
                model.obs_encoder, lr=obs_lr, weight_decay=obs_weight_decay, decay_all=model.decay_all_encoder_params
            )
        else:
            model.obs_encoder.requires_grad_(False).eval()

    groups = [group for group in groups if group["params"]]
    adamw["betas"] = tuple(adamw["betas"])
    return torch.optim.AdamW(groups, **adamw, fused=next(model.parameters()).is_cuda)


def record_param_names(model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
    """Record each group's parameter order and check coverage of trainable parameters."""
    unassigned = {param: name for name, param in model.named_parameters() if param.requires_grad}
    for group in optimizer.param_groups:
        group["param_names"] = [unassigned.pop(param) for param in group["params"]]

    if unassigned:
        raise ValueError(f"Trainable parameters missing from optimizer: {list(unassigned.values())}")


def load_optimizer_state(optimizer: torch.optim.Optimizer, state: dict[str, Any]) -> None:
    """Reject reordered parameters before AdamW attaches moments by position."""
    current_names = [group["param_names"] for group in optimizer.param_groups]
    saved_names = [group["param_names"] for group in state["param_groups"]]
    if current_names != saved_names:
        raise ValueError("Optimizer parameter groups changed")

    optimizer.load_state_dict(state)


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer, training: dict[str, Any], total_steps: int, global_step: int = 0
) -> torch.optim.lr_scheduler.LRScheduler:
    from transformers.optimization import get_cosine_with_min_lr_schedule_with_warmup as cosine_schedule

    warmup_steps = training["lr_warmup_steps"]
    min_lr_ratio = training["lr_min_ratio"]
    if not 0 <= warmup_steps < total_steps:
        raise ValueError(f"Expected 0 <= training.lr_warmup_steps < {total_steps} total steps, got {warmup_steps}")
    if not 0 <= min_lr_ratio <= 1:
        raise ValueError("training.lr_min_ratio must be in [0, 1]")

    # LambdaLR advances once at construction. AdamW restores each group's initial_lr.
    return cosine_schedule(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
        last_epoch=global_step - 1,
        min_lr_rate=min_lr_ratio,
    )


def optimizer_step(
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    loss: Tensor,
    max_grad_norm: float,
    *,
    ema: EMA | None = None,
) -> float:
    """Apply one update and return the learning rate used before the scheduler advances."""
    loss.backward()

    parameters = chain.from_iterable(group["params"] for group in optimizer.param_groups)
    if max_grad_norm:
        grad_norm = nn.utils.clip_grad_norm_(parameters, max_grad_norm)
    else:
        # Compute the norm without writing the gradients when clipping is disabled.
        grads = [p.grad for p in parameters if p.grad is not None]
        grad_norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))

    update_index = scheduler.last_epoch  # EMA decay uses the zero-based index of this update.
    if not (torch.isfinite(loss) & torch.isfinite(grad_norm)):
        raise FloatingPointError(f"Non-finite loss or gradient norm at step {update_index + 1}")

    lr = optimizer.param_groups[0]["lr"]
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)

    if ema is not None:
        ema.step(update_index)
    return lr
