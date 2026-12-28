"""HIVE flow matching with continuous interpolation and discrete GR00T time buckets."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

from dexmani_policy.common.validation import positive_int
from dexmani_policy.models.action.denoising.base import ActionDenoiser
from dexmani_policy.models.action.denoising.flow import flow_matching_pair

if TYPE_CHECKING:
    from dexmani_policy.models.action.backbones.gr00t_dit import GR00TDiT


def sample_time(actions: Tensor) -> Tensor:
    """Reverse the capped Beta(1.5, 1) draw in HIVE-Bench Eq. 3, with noise at t=0."""
    # Use (0, 1] for the inverse CDF so the last time bucket stays below t=1.
    cap = 0.999
    beta = (1 - torch.rand(len(actions), device=actions.device)).pow(2 / 3)
    return (cap - beta.clamp_max(cap)) / cap


class FlowMatchingActionHead(ActionDenoiser):
    """Fit a straight noise-to-action path and integrate its velocity with Euler steps."""

    def __init__(
        self, model: GR00TDiT, action_repeat: int, num_timestep_buckets: int, num_inference_steps: int
    ) -> None:
        super().__init__(model, num_inference_steps, action_repeat)
        self.num_timestep_buckets = positive_int(num_timestep_buckets, "num_timestep_buckets")

    def forward(self, visual_tokens: Tensor, state: Tensor | None, actions: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        actions = self.repeat_actions(visual_tokens, actions)
        prefix, visual_kv = self.model.prepare_condition(visual_tokens, state, action_repeat=self.action_repeat)

        # Interpolate at continuous flow time. Only the DiT input uses integer buckets.
        t = sample_time(actions)
        noise = torch.randn_like(actions)
        x_t, v_target = flow_matching_pair(actions, noise, t)
        bucket = (t * self.num_timestep_buckets).long()

        v_pred = self.model(x_t, bucket, prefix, visual_kv)
        return F.mse_loss(v_pred.float(), v_target.float()), {}

    @torch.no_grad()
    def conditional_sample(
        self,
        visual_tokens: Tensor,
        state: Tensor | None,
        *,
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        prefix, visual_kv = self.model.prepare_condition(visual_tokens, state)
        x_t = self.initial_sample(visual_tokens, noise, generator)

        # Bucket indices discretize the model input. Euler steps still span a unit interval.
        steps = self.num_inference_steps
        buckets = torch.arange(steps, device=x_t.device) * self.num_timestep_buckets // steps

        for bucket in buckets:
            v_pred = self.model(x_t, bucket.expand(len(x_t)), prefix, visual_kv)
            x_t = torch.add(x_t, v_pred, alpha=1 / steps)
        return x_t
