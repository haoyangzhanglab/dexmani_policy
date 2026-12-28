"""EMA teacher weights for consistency training and policy evaluation."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.modules.batchnorm import _BatchNorm


class EMA:
    """Exponential moving average with power-law warmup and direct BatchNorm sync."""

    def __init__(self, model: nn.Module, cfg: dict[str, Any]) -> None:
        self.cfg = cfg

        # A frozen backbone is identical in both models. Share its weights, keep buffers independent.
        frozen_params = {id(p): p for p in model.parameters() if not p.requires_grad}
        self.model = deepcopy(model, memo=frozen_params).eval().requires_grad_(False)

        # Pair each tensor once, including tied weights. BatchNorm tracks live statistics.
        ema_pairs: dict[Tensor, Tensor] = {}
        batch_norm_pairs: dict[Tensor, Tensor] = {}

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
