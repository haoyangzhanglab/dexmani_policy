"""Encode per-frame robot state and attach it to visual tokens."""

import torch
from torch import nn


class StateEncoder(nn.Sequential):
    """Embed one proprioceptive vector per sensor frame."""

    def __init__(self, state_dim: int, out_dim: int) -> None:
        super().__init__(nn.Linear(state_dim, 64), nn.ReLU(), nn.Linear(64, out_dim))
        self.out_dim = out_dim


def fuse_frame_tokens(scene: torch.Tensor, state: torch.Tensor, n_obs_steps: int) -> torch.Tensor:
    """Append same-frame state to point or patch tokens and restore [B, T, N, D]."""
    state = state.unsqueeze(1).expand(-1, scene.size(1), -1)
    return torch.cat((scene, state), dim=-1).unflatten(0, (-1, n_obs_steps))
