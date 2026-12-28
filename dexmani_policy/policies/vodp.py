"""Single-frame VO-DP with a globally conditioned U-Net."""

from typing import Any

from dexmani_policy.models.action.backbones.unet1d import ConditionalUnet1D
from dexmani_policy.models.action.denoising.diffusion import DiffusionDecoder
from dexmani_policy.models.obs.vodp import VODPObsEncoder
from dexmani_policy.policies.base import DenoisingPolicy


class VODPPolicy(DenoisingPolicy):
    """Predict joint actions from one RGB frame and the current joint state."""

    supported_action_keys = ("action",)

    def __init__(
        self,
        horizon: int,
        n_obs_steps: int,
        action_dim: int,
        encoder: dict[str, Any],
        backbone: dict[str, Any],
        decoder: dict[str, Any],
    ) -> None:
        super().__init__(horizon, n_obs_steps)
        if n_obs_steps != 1:
            raise ValueError("VO-DP requires one observation per action window")

        self.obs_encoder = VODPObsEncoder(**encoder)

        unet = ConditionalUnet1D(
            horizon=horizon, input_dim=action_dim, context_dim=self.obs_encoder.out_dim, **backbone
        )
        self.action_decoder = DiffusionDecoder(unet, **decoder)

    def prepare_for_inference(self) -> None:
        self.obs_encoder.prepare_for_inference()
