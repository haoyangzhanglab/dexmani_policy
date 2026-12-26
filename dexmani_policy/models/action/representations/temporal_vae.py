"""Temporal action VAE with a GRU encoder and an MLP segment decoder."""

import torch
from einops import rearrange
from torch import nn

from dexmani_policy.models.layers import build_mlp


class TemporalActionVAE(nn.Module):
    """Infer one Gaussian per action segment and reconstruct contiguous segments in parallel."""

    def __init__(self, action_dim: int, segment_length: int, latent_dim: int, hidden_dim: int, *, horizon: int) -> None:
        super().__init__()
        self.segment_length = segment_length
        self.num_segments, remainder = divmod(horizon, segment_length)
        if remainder:
            raise ValueError("horizon must be divisible by segment_length")
        self.latent_dim = latent_dim
        self.embedding = nn.Sequential(
            nn.Conv1d(action_dim, hidden_dim, kernel_size=segment_length, stride=segment_length), nn.ReLU()
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.posterior = nn.Linear(hidden_dim, 2 * latent_dim)
        self.decoder = build_mlp([latent_dim, hidden_dim, hidden_dim, segment_length * action_dim], activation=nn.ReLU)

    def encode(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        segments = self.embedding(actions.transpose(1, 2)).transpose(1, 2)
        history, _ = self.gru(segments)
        return self.posterior(history).chunk(2, dim=-1)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return rearrange(self.decoder(latent), "b segment (step d) -> b (segment step) d", step=self.segment_length)
