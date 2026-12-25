"""CordViP diffusion conditioned on hand-object interactions."""

from dexmani_policy.models.obs.correspondence.cordvip import CordViPEncoder
from dexmani_policy.policies.dp import DiffusionPolicy


class CordViPPolicy(DiffusionPolicy):
    encoder_class = CordViPEncoder
    supported_action_keys = ("action",)
    decay_all_encoder_params = True
    decay_all_decoder_params = True

    def __init__(self, horizon, n_obs_steps, action_dim, encoder, backbone, decoder, center_rotvec=False):
        if action_dim != 19 or encoder["pc_dim"] != 3:
            raise ValueError("CordViP uses XYZ and arm7+hand12 state/actions")
        super().__init__(horizon, n_obs_steps, action_dim, encoder, backbone, decoder, center_rotvec)
