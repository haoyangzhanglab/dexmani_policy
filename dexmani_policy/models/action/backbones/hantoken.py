"""HanToken wrist and finger trajectories over non-overlapping time blocks."""

import torch
from torch import nn
from torch.nn import functional as F

from dexmani_policy.models.embeddings import apply_rotary_pos_emb


class HanTokenBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.action_norm = nn.LayerNorm(hidden_dim)
        self.action_qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.obs_kv = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        mlp_dim = int(mlp_ratio * hidden_dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, mlp_dim),
            nn.GELU(), nn.Linear(mlp_dim, hidden_dim),
        )

    def forward(
        self, actions: torch.Tensor, obs: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    ) -> torch.Tensor:
        # Group by projection, then expose [batch, heads, tokens, head_dim] for SDPA.
        qkv = self.action_qkv(self.action_norm(actions)).unflatten(-1, (3, self.num_heads, -1))
        kv = self.obs_kv(obs).unflatten(-1, (2, self.num_heads, -1))
        q, k, v = qkv.transpose(1, 3).unbind(2)
        obs_k, obs_v = kv.transpose(1, 3).unbind(2)
        q = apply_rotary_pos_emb(q, cos, sin)
        k = apply_rotary_pos_emb(k, cos, sin)
        update = F.scaled_dot_product_attention(q, torch.cat((obs_k, k), 2), torch.cat((obs_v, v), 2))
        actions = actions + self.out(update.transpose(1, 2).flatten(2))
        return actions + self.ffn(actions)


class HanTokenBackbone(nn.Module):
    def __init__(
        self, future_steps: int, block_size: int, hidden_dim: int, depth: int, num_heads: int, mlp_ratio: float,
    ) -> None:
        super().__init__()
        if block_size <= 0 or future_steps % block_size:
            raise ValueError("future_steps must be divisible by a positive block_size")
        if hidden_dim % (6 * num_heads):
            raise ValueError("Each head needs three even-width rotary subspaces")
        self.num_blocks = future_steps // block_size
        self.wrist_embedding = nn.Linear(6, hidden_dim)
        # The omitted future command inputs of Eq. (3) are identically zero.
        self.joint_embedding = nn.Linear(1, hidden_dim)
        self.finger_embedding = nn.Embedding(4, hidden_dim)

        joints = torch.arange(16)
        finger, depth_id = joints // 4, joints % 4
        self.register_buffer("finger", finger, persistent=False)
        # Wrist first (identity finger/depth rotations), then joint-major, block-minor.
        anatomy = torch.stack((finger, depth_id), dim=-1)
        anatomy = F.pad(anatomy, (0, 0, 1, 0)).repeat_interleave(self.num_blocks, dim=0)
        block_index = torch.arange(self.num_blocks).repeat(17)
        positions = torch.cat((anatomy, block_index[:, None]), dim=-1)
        axis_dim = hidden_dim // num_heads // 3
        frequency = 10000 ** (-torch.arange(0, axis_dim, 2).float() / axis_dim)
        angles = (positions.unsqueeze(-1) * frequency).flatten(1)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

        self.blocks = nn.ModuleList(HanTokenBlock(hidden_dim, num_heads, mlp_ratio) for _ in range(depth))
        self.hand_readout = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, block_size))
        self.wrist_readout = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 6 * block_size))

    def forward(self, obs: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        wrist = self.wrist_embedding(current[:, :6]).unsqueeze(1).expand(-1, self.num_blocks, -1)
        hand = self.joint_embedding(current[:, 6:, None]) + self.finger_embedding(self.finger)
        hand = hand.unsqueeze(2).expand(-1, -1, self.num_blocks, -1)
        action_tokens = torch.cat((wrist.unsqueeze(1), hand), dim=1).flatten(1, 2)
        for block in self.blocks:
            action_tokens = block(action_tokens, obs, self.cos, self.sin)

        wrist = self.wrist_readout(action_tokens[:, :self.num_blocks]).reshape(current.size(0), -1, 6)
        hand = action_tokens[:, self.num_blocks:].unflatten(1, (16, self.num_blocks))
        hand = self.hand_readout(hand).flatten(2, 3).transpose(1, 2)
        return torch.cat((wrist, hand), dim=-1)
