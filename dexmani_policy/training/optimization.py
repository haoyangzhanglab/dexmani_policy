import torch
from torch.nn.modules.batchnorm import _BatchNorm

from dexmani_policy.training.logging import accumulate_metrics, scalar_metrics


def restore_optimizer(optimizer, state):
    groups, saved = optimizer.param_groups, state["param_groups"]
    if [g["param_names"] for g in groups] != [g["param_names"] for g in saved]:
        raise ValueError("Optimizer parameter groups changed")
    optimizer.load_state_dict(state)


def backward_microbatches(iterator, group_size, parameters, forward, *, device, log_metrics):
    if group_size == 1:
        loss, metrics, _ = forward(next(iterator), log_metrics=log_metrics)
        finite_loss = torch.isfinite(loss.detach())
        loss.backward()
        return finite_loss, dict(scalar_metrics(metrics)) if log_metrics else {}

    finite_loss = torch.ones((), dtype=torch.bool, device=device)
    totals: dict[str, torch.Tensor | float] = {}
    sample_count = 0
    for _ in range(group_size):
        loss, metrics, count = forward(next(iterator), log_metrics=log_metrics)
        sample_count += count
        finite_loss.logical_and_(torch.isfinite(loss.detach()))
        (loss * count if count != 1 else loss).backward()
        if log_metrics:
            accumulate_metrics(totals, metrics, weight=count)
    grads = [p.grad for p in parameters if p.grad is not None]
    if grads:
        torch._foreach_div_(grads, sample_count)
    return finite_loss, {key: value / sample_count for key, value in totals.items()}


@torch.no_grad()
def clip_gradients(parameters, finite_loss, max_grad_norm=0.0, *, step):
    if max_grad_norm:
        norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
    else:
        # Clipping at infinity still writes every gradient in PyTorch 2.4.
        if isinstance(parameters, torch.Tensor):
            parameters = (parameters,)
        grads = [p.grad for p in parameters if p.grad is not None]
        if grads:
            device = grads[0].device
            norms = torch._foreach_norm(grads)
            norm = torch.linalg.vector_norm(torch.stack([n.to(device) for n in norms]))
        else:
            norm = finite_loss.new_zeros((), dtype=torch.float32)
    if not (finite_loss & torch.isfinite(norm)):
        raise FloatingPointError(f"Non-finite loss or gradient norm at step {step}")
    return norm


def build_optimizer(
    model,
    lr: float,
    weight_decay: float,
    obs_lr: float | None = None,
    obs_weight_decay: float | None = None,
    betas: tuple[float, float] = (0.95, 0.999),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Check trainable parameter coverage and retain parameter names for resume."""
    obs_lr = obs_lr if obs_lr is not None else lr
    obs_weight_decay = obs_weight_decay if obs_weight_decay is not None else weight_decay
    groups = model.optimizer_groups(lr, obs_lr, weight_decay, obs_weight_decay)
    groups = [group for group in groups if group["params"]]
    names = {param: name for name, param in model.named_parameters() if param.requires_grad}
    grouped = [param for group in groups for param in group["params"]]
    if len(grouped) != len(names) or set(grouped) != names.keys():
        raise ValueError("Optimizer groups must contain each trainable parameter exactly once")

    for group in groups:
        group["param_names"] = [names[p] for p in group["params"]]
    beta1, beta2 = betas
    return torch.optim.AdamW(
        groups,
        lr=lr,
        betas=(beta1, beta2),
        eps=eps,
        fused=next(model.parameters()).is_cuda,
    )


class EMA:
    """Exponential moving average with power-law warmup and direct BatchNorm sync."""

    def __init__(
        self,
        model: torch.nn.Module,
        ema_model: torch.nn.Module,
        update_after_step: int = 0,
        inv_gamma: float = 1.0,
        power: float = 2 / 3,
        min_value: float = 0.0,
        max_value: float = 0.9999,
    ) -> None:
        ema_model.eval()
        ema_model.requires_grad_(False)
        self.batch_norm_state: list[torch.Tensor] = []
        self.ema_batch_norm_state: list[torch.Tensor] = []
        batch_norm_parameters: set[torch.nn.Parameter] = set()
        for module, ema_module in zip(model.modules(), ema_model.modules()):
            if isinstance(module, _BatchNorm):
                batch_norm_parameters.update(module.parameters(recurse=False))
                if module.training:
                    self.batch_norm_state.extend(module.buffers(recurse=False))
                    self.ema_batch_norm_state.extend(ema_module.buffers(recurse=False))

        self.parameters: list[torch.Tensor] = []
        self.ema_parameters: list[torch.Tensor] = []
        for param, ema_param in zip(model.parameters(), ema_model.parameters()):
            if not param.requires_grad:
                continue
            if param in batch_norm_parameters:
                self.batch_norm_state.append(param)
                self.ema_batch_norm_state.append(ema_param)
            else:
                self.parameters.append(param)
                self.ema_parameters.append(ema_param)
        self.update_after_step = update_after_step
        self.inv_gamma = inv_gamma
        self.power = power
        self.min_value = min_value
        self.max_value = max_value

    def get_decay(self, global_step: int) -> float:
        """The first update_after_step + 2 optimizer updates have zero decay."""
        step = max(0, global_step - self.update_after_step - 1)
        if step == 0:
            return 0.0
        value = 1 - (1 + step / self.inv_gamma) ** -self.power
        return max(self.min_value, min(value, self.max_value))

    @torch.no_grad()
    def step(self, global_step: int) -> None:
        if self.parameters:
            torch._foreach_lerp_(self.ema_parameters, self.parameters, 1 - self.get_decay(global_step))
        if self.batch_norm_state:
            torch._foreach_copy_(self.ema_batch_norm_state, self.batch_norm_state)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    name: str,
    num_warmup_steps: int,
    num_training_steps: int,
    *,
    lr_min_ratio: float | None = None,
    state: dict | None = None,
) -> torch.optim.lr_scheduler.LambdaLR:
    if type(num_warmup_steps) is not int or num_warmup_steps < 0:
        raise ValueError("Scheduler warmup steps must be a nonnegative integer")
    # LambdaLR takes its first step during construction using the current budget.
    last_epoch = state["last_epoch"] - 1 if state is not None else -1
    if name == "cosine_with_min_lr":
        from transformers.optimization import (
            get_cosine_with_min_lr_schedule_with_warmup,
        )

        if lr_min_ratio is None or not 0 <= lr_min_ratio < 1:
            raise ValueError("training.lr_min_ratio must satisfy 0 <= lr_min_ratio < 1")
        if num_warmup_steps >= num_training_steps:
            raise ValueError("Scheduler warmup steps must be less than total updates for cosine_with_min_lr")
        scheduler = get_cosine_with_min_lr_schedule_with_warmup(
            optimizer, num_warmup_steps, num_training_steps, last_epoch=last_epoch, min_lr_rate=lr_min_ratio,
        )
    else:
        if lr_min_ratio is not None:
            raise ValueError("training.lr_min_ratio requires cosine_with_min_lr")
        from diffusers.optimization import get_scheduler as diffusion_scheduler

        scheduler = diffusion_scheduler(
            name, optimizer=optimizer, num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps, last_epoch=last_epoch,
        )
    if state is not None:
        scheduler.load_state_dict({**state, "_last_lr": scheduler.get_last_lr()})
    return scheduler
