"""Proprioceptive state encoder."""

import torch
from torch import nn

from dexmani_policy.agents.modules import build_mlp


class StateEncoder(nn.Module):
    def __init__(self, state_dim: int, out_dim: int):
        super().__init__()
        self.out_dim = out_dim
        self.mlp = build_mlp([state_dim, 64, out_dim], activation=nn.ReLU, normalize=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)
