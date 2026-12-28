"""Encode per-frame robot state and attach it to visual tokens."""

import torch
from torch import nn


class StateEncoder(nn.Sequential):
    """Embed each frame and optionally drop the whole state history of a training sample."""

    def __init__(
        self, state_dim: int, out_dim: int, n_obs_steps: int, state_dropout_prob: float, *, hidden_dim: int = 64
    ) -> None:
        super().__init__(nn.Linear(state_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, out_dim))
        if not 0 <= state_dropout_prob <= 1:
            raise ValueError("state_dropout_prob must be in [0, 1]")
        self.out_dim = out_dim
        self.n_obs_steps = n_obs_steps
        self.state_dropout_prob = state_dropout_prob

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        features = super().forward(state)

        if self.training and self.state_dropout_prob:
            # Share one mask across frames before broadcasting to points or repeating noisy trajectories.
            state_history = features.reshape(-1, self.n_obs_steps, self.out_dim)
            keep_state = torch.rand((len(state_history), 1, 1), device=features.device) >= self.state_dropout_prob
            features = (state_history * keep_state).reshape_as(features)

        return features


def fuse_frame_tokens(scene: torch.Tensor, state: torch.Tensor, n_obs_steps: int) -> torch.Tensor:
    """Append same-frame state to point or patch tokens and restore [B, T, N, D]."""
    state = state.unsqueeze(1).expand(-1, scene.size(1), -1)
    return torch.cat((scene, state), dim=-1).unflatten(0, (-1, n_obs_steps))
