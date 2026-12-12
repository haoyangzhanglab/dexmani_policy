"""Continuous action segments with a recurrent variational encoder."""

import torch
from torch import nn

from dexmani_policy.agents.modules import build_mlp
from dexmani_policy.common.config import positive_int


class TemporalActionVAE(nn.Module):
    def __init__(
        self, action_dim: int, segment_length: int, latent_dim: int, hidden_dim: int,
        *, horizon: int, condition_dim: int = 0,
    ):
        super().__init__()
        self.segment_length = positive_int(segment_length, "segment_length")
        if horizon % segment_length:
            raise ValueError("horizon must be divisible by segment_length")
        self.num_segments = horizon // segment_length
        self.latent_dim = latent_dim
        self.embedding = nn.Sequential(
            nn.Conv1d(action_dim, hidden_dim, kernel_size=segment_length, stride=segment_length),
            nn.ReLU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.posterior: nn.Module
        if condition_dim:
            self.posterior = build_mlp([hidden_dim + condition_dim, hidden_dim, 2 * latent_dim])
            self.prior = build_mlp([condition_dim, hidden_dim, self.num_segments * 2 * latent_dim])
        else:
            self.posterior = nn.Linear(hidden_dim, 2 * latent_dim)
        self.decoder = build_mlp(
            [latent_dim, hidden_dim, hidden_dim, segment_length * action_dim], activation=nn.ReLU,
        )

    def encode(
        self, actions: torch.Tensor, condition: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        segments = self.embedding(actions.transpose(1, 2)).transpose(1, 2)
        history, _ = self.gru(segments)
        if condition is not None:
            context = condition[:, None].expand(-1, self.num_segments, -1)
            history = torch.cat((history, context), dim=-1)
        return self.posterior(history).chunk(2, dim=-1)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent).unflatten(-1, (self.segment_length, -1)).flatten(1, 2)
