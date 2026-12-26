"""AdamW parameter groups, cosine decay and the EMA teacher."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from itertools import chain
from typing import Any

import torch
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm
from torch.nn.modules.conv import _ConvNd

from dexmani_policy.common.validation import nonnegative_float


def adamw_groups(module: nn.Module, lr: float, weight_decay: float, *, decay_all: bool) -> list[dict[str, Any]]:
    """Keep registration order for full decay and name order for split AdamW groups."""
    parameters = ((name, p) for name, p in module.named_parameters() if p.requires_grad)
    if decay_all:
        return [{"params": [p for _, p in parameters], "lr": lr, "weight_decay": weight_decay}]

    modules = dict(module.named_modules())
    decay, no_decay = [], []
    for name, param in sorted(parameters):
        owner, _, field = name.rpartition(".")
        if field.endswith("weight") and isinstance(modules[owner], (nn.Linear, _ConvNd, nn.MultiheadAttention)):
            decay.append(param)
        else:
            no_decay.append(param)
    return [
        {"params": decay, "lr": lr, "weight_decay": weight_decay},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0},
    ]


def build_optimizer(
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float,
    betas: Sequence[float],
    obs_lr: float | None = None,
    obs_weight_decay: float | None = None,
) -> torch.optim.AdamW:
    """Check trainable parameter coverage and retain parameter names for resume."""
    # AdamW checkpoints store decoder groups first. Action-only training has no observation rate.
    groups = adamw_groups(model.action_decoder, lr, weight_decay, decay_all=model.decay_all_decoder_params)
    if obs_lr == 0:
        model.obs_encoder.requires_grad_(False).eval()
    elif obs_lr is not None:
        assert obs_weight_decay is not None
        groups.extend(
            adamw_groups(
                model.obs_encoder,
                nonnegative_float(obs_lr, "optimizer.obs_lr"),
                obs_weight_decay,
                decay_all=model.decay_all_encoder_params,
            )
        )
    groups = [group for group in groups if group["params"]]
    names = {param: name for name, param in model.named_parameters() if param.requires_grad}
    for group in groups:
        group["param_names"] = [names.pop(p) for p in group["params"]]
    if names:
        raise ValueError(f"Trainable parameters missing from optimizer: {list(names.values())}")
    beta1, beta2 = betas
    return torch.optim.AdamW(groups, lr=lr, betas=(beta1, beta2), fused=next(model.parameters()).is_cuda)


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer, training: dict[str, Any], total_steps: int, global_step: int = 0
) -> torch.optim.lr_scheduler.LRScheduler:
    from transformers.optimization import get_cosine_with_min_lr_schedule_with_warmup

    warmup, floor = training["lr_warmup_steps"], training["lr_min_ratio"]
    if not 0 <= warmup < total_steps:
        raise ValueError(f"Expected 0 <= training.lr_warmup_steps < {total_steps} total steps, got {warmup}")
    if not 0 <= floor <= 1:
        raise ValueError("training.lr_min_ratio must be in [0, 1]")
    # LambdaLR advances once at construction. AdamW restores each group's initial_lr.
    return get_cosine_with_min_lr_schedule_with_warmup(
        optimizer, warmup, total_steps, last_epoch=global_step - 1, min_lr_rate=floor
    )


class EMA:
    """Exponential moving average with power-law warmup and direct BatchNorm sync."""

    def __init__(self, model: torch.nn.Module, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        # A frozen backbone is identical in both models. Share its weights, keep buffers independent.
        frozen = {id(p): p for p in model.parameters() if not p.requires_grad}
        self.model = deepcopy(model, memo=frozen).eval().requires_grad_(False)
        # Pair each tensor once, including tied weights. BatchNorm tracks live statistics.
        averaged: dict[torch.Tensor, torch.Tensor] = {}
        copied: dict[torch.Tensor, torch.Tensor] = {}
        for source, target in zip(model.modules(), self.model.modules()):
            batch_norm = isinstance(source, _BatchNorm)
            if batch_norm and source.training:
                copied.update(zip(source.buffers(recurse=False), target.buffers(recurse=False)))
            pairs = copied if batch_norm else averaged
            for param, shadow in zip(source.parameters(recurse=False), target.parameters(recurse=False)):
                if param.requires_grad:
                    pairs[param] = shadow

        self.parameters, self.ema_parameters = tuple(averaged), tuple(averaged.values())
        self.batch_norm_state, self.ema_batch_norm_state = tuple(copied), tuple(copied.values())

    def get_decay(self, global_step: int) -> float:
        """The first update_after_step + 2 optimizer updates have zero decay."""
        cfg = self.cfg
        step = global_step - cfg["update_after_step"] - 1
        if step <= 0:
            return 0.0
        value = 1 - (1 + step / cfg["inv_gamma"]) ** -cfg["power"]
        return max(cfg["min_value"], min(value, cfg["max_value"]))

    @torch.no_grad()
    def step(self, global_step: int) -> None:
        if self.parameters:
            torch._foreach_lerp_(self.ema_parameters, self.parameters, 1 - self.get_decay(global_step))
        if self.batch_norm_state:
            torch._foreach_copy_(self.ema_batch_norm_state, self.batch_norm_state)


def optimizer_step(
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    loss: torch.Tensor,
    max_grad_norm: float,
    *,
    ema: EMA | None = None,
) -> float:
    """Apply one update and return the learning rate used before the scheduler advances."""
    loss.backward()
    groups = optimizer.param_groups
    lr = groups[0]["lr"]
    if max_grad_norm:
        parameters = chain.from_iterable(group["params"] for group in groups)
        norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
    else:
        # Clipping at infinity still writes every gradient in PyTorch 2.4.
        grads = [p.grad for group in groups for p in group["params"] if p.grad is not None]
        norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
    step = scheduler.last_epoch  # EMA decay uses the zero-based index of this update.
    if not (torch.isfinite(loss) & torch.isfinite(norm)):
        raise FloatingPointError(f"Non-finite loss or gradient norm at step {step + 1}")
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    if ema is not None:
        ema.step(step)
    return lr
