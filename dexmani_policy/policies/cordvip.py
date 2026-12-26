"""CordViP diffusion conditioned on hand-object interactions."""

from typing import Any

from dexmani_policy.models.obs.correspondence.cordvip import CordViPEncoder
from dexmani_policy.policies.components import UNetDiffusionPolicy


class CordViPPolicy(UNetDiffusionPolicy):
    """Condition a temporal U-Net on single-arm xArm and XHand interactions."""

    encoder_cls = CordViPEncoder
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
    ) -> None:
        if action_dim != 19 or encoder["pc_dim"] != 3:
            raise ValueError("CordViP uses XYZ and arm7+hand12 state/actions")
        super().__init__(horizon, n_obs_steps, action_dim, encoder, backbone, decoder)
