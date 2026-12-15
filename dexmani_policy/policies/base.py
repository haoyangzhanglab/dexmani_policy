"""Training and inference contract for action policies."""

from abc import ABC, abstractmethod

import torch

from dexmani_policy.models.action.denoising.base import ActionDenoiser
from dexmani_policy.models.action.sequence import ActionModel, DenoisingModel


class BasePolicy(ActionModel, ABC):
    """Observations [B, n_obs_steps, ...] end at t. Predicted actions start at t."""

    supports_rtc = False

    @abstractmethod
    def compute_loss(self, batch: dict, **kwargs) -> tuple[torch.Tensor, dict]:
        """Return scalar loss and metrics for observations and physical actions [B, horizon, D].

        Trainer passes ema_model as a keyword when requires_ema_for_loss is true.
        """
        ...

    @abstractmethod
    def predict_action(
        self, obs_dict: dict, *, generator: torch.Generator | None = None,
        rtc_prefix: torch.Tensor | None = None, delay_steps: int = 0, rtc_guidance_cap: float = 0.0,
    ) -> torch.Tensor:
        """Return physical actions [B, future_steps, D]. The runner chooses how many to execute."""
        ...


class DenoisingPolicy(DenoisingModel, BasePolicy):
    """Diffusion and flow policies supply the denoiser and their own training objective."""

    action_decoder: ActionDenoiser
