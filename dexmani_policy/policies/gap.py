"""Action-Geometry Prediction with a frozen 3D geometric prior."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.common.observations import PolicyBatch
from dexmani_policy.models.action.backbones.gap import GAPTransformer
from dexmani_policy.models.action.denoising.diffusion import DiffusionDecoder
from dexmani_policy.models.obs.gap import GAPObsEncoder
from dexmani_policy.policies.base import DenoisingPolicy

if TYPE_CHECKING:
    from dexmani_policy.datasets.variants.gap import GAPBatch


class GAPPolicy(DenoisingPolicy):
    """Diffuse only the action chunk and regress its last frame's Pi3 features."""

    supported_action_keys = ("action",)
    decay_all_encoder_params = True
    decay_all_decoder_params = True

    def __init__(
        self,
        horizon: int,
        n_obs_steps: int,
        action_dim: int,
        encoder: dict[str, Any],
        backbone: dict[str, Any],
        decoder: dict[str, Any],
        pi3_loss_weight: float,
    ) -> None:
        super().__init__(horizon, n_obs_steps)
        self.pi3_loss_weight = pi3_loss_weight

        self.obs_encoder = GAPObsEncoder(**encoder)

        model = GAPTransformer(
            horizon=horizon,
            action_dim=action_dim,
            feature_dim=encoder["feature_dim"],
            pi3_grid=self.obs_encoder.pi3_grid,
            **backbone,
        )
        self.action_decoder = DiffusionDecoder(model, prediction_type="sample", action_repeat=1, **decoder)

    def prepare_for_inference(self) -> None:
        self.obs_encoder.prepare_for_inference()

    def forward(self, batch: PolicyBatch, **loss_inputs: nn.Module) -> tuple[Tensor, dict[str, Tensor]]:
        context = self.encode_obs(batch["obs"])
        actions = self.encode_actions(batch["action"])

        # Draw t before noise to preserve GAP's seeded training pairs.
        noise_levels = self.action_decoder.noise_levels
        t = torch.randint(len(noise_levels), (len(actions),), device=actions.device)
        alpha, sigma = noise_levels[t, None, None].unbind(-1)
        x_t = alpha * actions + sigma * torch.randn_like(actions)

        action_pred, pi3_pred = self.action_decoder.model(x_t, t, context, predict_geometry=True)

        pi3_target = cast("GAPBatch", batch)["future_pi3_features"]
        if pi3_pred.shape != pi3_target.shape:
            raise ValueError(f"Pi3 prediction {pi3_pred.shape} and target {pi3_target.shape} must match")

        action_loss = F.mse_loss(action_pred, actions)
        pi3_loss = F.mse_loss(pi3_pred, pi3_target)
        loss = action_loss + self.pi3_loss_weight * pi3_loss
        return loss, {"action_loss": action_loss, "pi3_loss": pi3_loss}
