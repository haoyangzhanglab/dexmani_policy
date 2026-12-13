from copy import deepcopy

import torch
from torch.nn.modules.batchnorm import _BatchNorm


@torch.no_grad()
def clip_gradients(parameters, finite_loss, max_grad_norm=0.0, *, step):
    if max_grad_norm:
        norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
    else:
        # Clipping at infinity still writes every gradient in PyTorch 2.4.
        grads = [p.grad for p in parameters if p.grad is not None]
        norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
    if not (finite_loss & torch.isfinite(norm)):
        raise FloatingPointError(f"Non-finite loss or gradient norm at step {step}")
    return norm


def build_optimizer(
    model,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float],
    obs_lr: float | None = None,
    obs_weight_decay: float | None = None,
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Check trainable parameter coverage and retain parameter names for resume."""
    obs_lr = lr if obs_lr is None else obs_lr
    if obs_lr < 0:
        raise ValueError("optimizer.obs_lr must be non-negative")
    obs_weight_decay = obs_weight_decay if obs_weight_decay is not None else weight_decay
    groups = model.optimizer_groups(lr, obs_lr, weight_decay, obs_weight_decay)
    groups = [group for group in groups if group["params"]]
    names = {param: name for name, param in model.named_parameters() if param.requires_grad}
    for group in groups:
        group["param_names"] = [names.pop(p) for p in group["params"]]
    if names:
        raise ValueError(f"Trainable parameters missing from optimizer: {list(names.values())}")
    return torch.optim.AdamW(
        groups,
        lr=lr,
        betas=tuple(betas),
        eps=eps,
        fused=next(model.parameters()).is_cuda,
    )


class EMA:
    """Exponential moving average with power-law warmup and direct BatchNorm sync."""

    def __init__(self, model: torch.nn.Module, cfg) -> None:
        self.cfg = dict(cfg)
        self.model = deepcopy(model).eval().requires_grad_(False)
        # Pair each tensor once, including tied weights. BatchNorm tracks live statistics.
        averaged, copied = {}, {}
        for source, target in zip(model.modules(), self.model.modules(), strict=True):
            batch_norm = isinstance(source, _BatchNorm)
            if batch_norm and source.training:
                copied.update(zip(source.buffers(recurse=False), target.buffers(recurse=False), strict=True))
            pairs = copied if batch_norm else averaged
            for param, shadow in zip(source.parameters(recurse=False), target.parameters(recurse=False), strict=True):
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


def build_scheduler(optimizer, name, num_warmup_steps, num_training_steps, *, global_step=0, lr_min_ratio=None):
    # LambdaLR advances once at construction. The optimizer restores each group's initial_lr.
    last_epoch = global_step - 1
    if num_warmup_steps < 0:
        raise ValueError("Warmup steps must be nonnegative")
    if name == "cosine_with_min_lr":
        from transformers.optimization import (
            get_cosine_with_min_lr_schedule_with_warmup,
        )

        if lr_min_ratio is None or not 0 <= lr_min_ratio < 1 or num_warmup_steps >= num_training_steps:
            raise ValueError("Cosine decay requires 0 <= lr_min_ratio < 1 and warmup shorter than training")
        return get_cosine_with_min_lr_schedule_with_warmup(
            optimizer, num_warmup_steps, num_training_steps, last_epoch=last_epoch, min_lr_rate=lr_min_ratio,
        )

    from diffusers.optimization import get_scheduler

    if lr_min_ratio is not None:
        raise ValueError("training.lr_min_ratio requires cosine_with_min_lr")
    return get_scheduler(
        name, optimizer=optimizer, num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps, last_epoch=last_epoch,
    )
