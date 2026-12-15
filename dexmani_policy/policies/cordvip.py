"""CordViP diffusion conditioned on hand-object interactions."""

from dexmani_policy.models.action.backbones.unet1d import ConditionalUnet1D
from dexmani_policy.models.action.denoising.diffusion import DiffusionDecoder
from dexmani_policy.models.obs.intermediate.cordvip import CordViPEncoder
from dexmani_policy.policies.base import DenoisingPolicy


class CordViPPolicy(DenoisingPolicy):
    supported_action_keys = ("action",)
    supports_rtc = True
    decay_all_encoder_params = True
    decay_all_decoder_params = True

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        if action_dim != 19 or encoder["pc_dim"] != 3:
            raise ValueError("CordViP uses XYZ and arm7+hand12 state/actions")

        self.obs_encoder = CordViPEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_backbone = ConditionalUnet1D(
            horizon=horizon, input_dim=action_dim, context_dim=self.obs_encoder.out_dim, **backbone,
        )
        self.action_decoder = DiffusionDecoder(action_backbone, **decoder)

    def compute_loss(self, batch: dict):
        cond = self.encode_obs(batch["obs"])
        normalized_actions = self.normalize_actions(batch["action"])
        return self.action_decoder.compute_loss(cond, normalized_actions)
