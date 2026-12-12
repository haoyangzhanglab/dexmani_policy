"""Proprioceptive state encoder."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from dexmani_policy.agents.modules import build_mlp


class StateEncoder(nn.Module):
    def __init__(
        self,
        state_dim: int,
        out_dim: int = 64,
        hidden_dims: Sequence[int] = (64,),
    ):
        super().__init__()
        self.out_dim = out_dim
        self.mlp = build_mlp([state_dim, *hidden_dims, out_dim], activation=nn.ReLU, normalize=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)
