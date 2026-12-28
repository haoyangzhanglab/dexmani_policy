"""AdamW parameter groups, cosine decay and the EMA teacher."""

from __future__ import annotations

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
        module_name, _, param_name = name.rpartition(".")
        if param_name.endswith("weight") and isinstance(
            modules[module_name], (nn.Linear, _ConvNd, nn.MultiheadAttention)
        ):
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
        model.action_decoder, adamw["lr"], adamw["weight_decay"], decay_all=model.decay_all_decoder_params
    )

    if obs_lr is not None:
        obs_weight_decay = adamw.pop("obs_weight_decay")
        if nonnegative_float(obs_lr, "optimizer.obs_lr") > 0:
            groups += adamw_groups(
                model.obs_encoder, obs_lr, obs_weight_decay, decay_all=model.decay_all_encoder_params
            )
        else:
            model.obs_encoder.requires_grad_(False).eval()

    groups = [group for group in groups if group["params"]]
    adamw["betas"] = tuple(adamw["betas"])
    return torch.optim.AdamW(groups, **adamw, fused=next(model.parameters()).is_cuda)


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer, training: dict[str, Any], total_steps: int, global_step: int = 0
) -> torch.optim.lr_scheduler.LRScheduler:
    from transformers.optimization import get_cosine_with_min_lr_schedule_with_warmup

    warmup_steps, min_lr_ratio = training["lr_warmup_steps"], training["lr_min_ratio"]
    if not 0 <= warmup_steps < total_steps:
        raise ValueError(f"Expected 0 <= training.lr_warmup_steps < {total_steps} total steps, got {warmup_steps}")
    if not 0 <= min_lr_ratio <= 1:
        raise ValueError("training.lr_min_ratio must be in [0, 1]")

    # LambdaLR advances once at construction. AdamW restores each group's initial_lr.
    return get_cosine_with_min_lr_schedule_with_warmup(
        optimizer, warmup_steps, total_steps, last_epoch=global_step - 1, min_lr_rate=min_lr_ratio
    )


class EMA:
    """Exponential moving average with power-law warmup and direct BatchNorm sync."""

    def __init__(self, model: torch.nn.Module, cfg: dict[str, Any]) -> None:
        self.cfg = cfg

        # A frozen backbone is identical in both models. Share its weights, keep buffers independent.
        frozen_params = {id(p): p for p in model.parameters() if not p.requires_grad}
        self.model = deepcopy(model, memo=frozen_params).eval().requires_grad_(False)

        # Pair each tensor once, including tied weights. BatchNorm tracks live statistics.
        ema_pairs: dict[torch.Tensor, torch.Tensor] = {}
        batch_norm_pairs: dict[torch.Tensor, torch.Tensor] = {}

        for live_module, ema_module in zip(model.modules(), self.model.modules()):
            is_batch_norm = isinstance(live_module, _BatchNorm)
            if is_batch_norm and live_module.training:
                batch_norm_pairs.update(zip(live_module.buffers(recurse=False), ema_module.buffers(recurse=False)))

            pairs = batch_norm_pairs if is_batch_norm else ema_pairs
            for param, shadow in zip(live_module.parameters(recurse=False), ema_module.parameters(recurse=False)):
                if param.requires_grad:
                    pairs[param] = shadow

        self.parameters, self.ema_parameters = tuple(ema_pairs), tuple(ema_pairs.values())
        self.batch_norm_state, self.ema_batch_norm_state = tuple(batch_norm_pairs), tuple(batch_norm_pairs.values())

    def get_decay(self, global_step: int) -> float:
        """The first update_after_step + 2 optimizer updates have zero decay."""
        cfg = self.cfg
        decay_step = global_step - cfg["update_after_step"] - 1
        if decay_step <= 0:
            return 0.0

        decay = 1 - (1 + decay_step / cfg["inv_gamma"]) ** -cfg["power"]
        return max(cfg["min_value"], min(decay, cfg["max_value"]))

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
