"""HanToken wrist and finger trajectories over non-overlapping time blocks."""

import torch
from torch import nn

from dexmani_policy.models.embeddings import apply_rotary_pos_emb, rotary_frequencies
from dexmani_policy.models.layers import split_projections


class HanTokenBlock(nn.Module):
    """Let each action attend jointly to anatomical neighbors and visual observations."""

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.action_norm = nn.LayerNorm(hidden_dim)
        self.action_qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.obs_kv = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        mlp_dim = int(mlp_ratio * hidden_dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, hidden_dim)
        )

    def forward(self, actions: torch.Tensor, obs: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        q, k, v = split_projections(self.action_qkv(self.action_norm(actions)), self.num_heads, count=3)
        obs_k, obs_v = split_projections(self.obs_kv(obs), self.num_heads, count=2)
        # Only action pairs share anatomy and block coordinates. Both read paths
        # compete in a single softmax, with unrotated queries for observations.
        rotated_q = apply_rotary_pos_emb(q, cos, sin)
        rotated_k = apply_rotary_pos_emb(k, cos, sin)
        action_logits = rotated_q @ rotated_k.transpose(-1, -2)
        obs_logits = q @ obs_k.transpose(-1, -2)
        logits = torch.cat((action_logits, obs_logits), dim=-1) * q.size(-1) ** -0.5
        update = logits.softmax(dim=-1) @ torch.cat((v, obs_v), dim=2)
        actions = actions + self.out(update.transpose(1, 2).flatten(2))
        return actions + self.ffn(actions)


class HanTokenBackbone(nn.Module):
    """Decode one wrist and sixteen joint trajectories in parallel over future time blocks."""

    def __init__(
        self, future_steps: int, block_size: int, hidden_dim: int, depth: int, num_heads: int, mlp_ratio: float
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
        self.register_buffer("finger", finger)
        # Allegro joint order is index, middle, ring, thumb. HanToken assigns
        # chain 0 to the thumb and a separate chain 5 to the wrist.
        chain = torch.tensor([1, 2, 3, 0])[finger]
        anatomy = torch.cat((torch.tensor([[5, 0]]), torch.stack((chain, depth_id), dim=-1)))
        anatomy = anatomy.repeat_interleave(self.num_blocks, dim=0)
        block_index = torch.arange(self.num_blocks).repeat(17)
        positions = torch.cat((anatomy, block_index[:, None]), dim=-1)
        axis_dim = hidden_dim // num_heads // 3
        angles = (positions.unsqueeze(-1) * rotary_frequencies(axis_dim)).flatten(1)
        # The learned attention depends on this exact joint layout and rotary basis.
        self.register_buffer("cos", angles.cos())
        self.register_buffer("sin", angles.sin())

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

        wrist = self.wrist_readout(action_tokens[:, : self.num_blocks]).reshape(current.size(0), -1, 6)
        hand = action_tokens[:, self.num_blocks :].unflatten(1, (16, self.num_blocks))
        hand = self.hand_readout(hand).flatten(2, 3).transpose(1, 2)
        return torch.cat((wrist, hand), dim=-1)
