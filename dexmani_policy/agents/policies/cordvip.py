from __future__ import annotations

import torch
from torch import nn

from dexmani_policy.agents.obs_encoder.cordvip import ContactCoordinationEncoder
from dexmani_policy.agents.policies.dp import DP


class CordViPEncoder(nn.Module):
    def __init__(self, n_obs_steps):
        super().__init__()
        self.interaction_encoder = ContactCoordinationEncoder()
        self.n_obs_steps = n_obs_steps
        self.out_dim = n_obs_steps * self.interaction_encoder.out_dim

    def forward(self, obs):
        sequence = {
            key: value.unflatten(0, (-1, self.n_obs_steps))
            for key, value in obs.items()
        }
        return torch.cat(self.interaction_encoder(sequence), dim=-1).flatten(1)


class CordViP(DP):
    encoder_class = CordViPEncoder
    supported_action_keys = ("action",)
    decay_all_encoder_params = True
    decay_all_decoder_params = True

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        backbone: dict, decoder: dict,
    ) -> None:
        if action_dim != 19:
            raise ValueError("CordViP uses XYZ and arm7+hand12 state/actions")

        super().__init__(
            horizon, n_obs_steps, action_dim, encoder={}, backbone=backbone, decoder=decoder,
        )
