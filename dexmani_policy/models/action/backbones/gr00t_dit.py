"""GR00T DiT for HIVE-Bench's single-task, patch-conditioned velocity field."""

import torch
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.models.action.backbones.transformer import CrossAttention, KeyValue
from dexmani_policy.models.embeddings import POS_ENCODING_BASE
from dexmani_policy.models.layers import WEIGHT_INIT_STD, build_mlp, modulate
from dexmani_policy.models.obs.proprio import StateEncoder

VisualKV = tuple[KeyValue | None, ...]


class ActionEncoder(nn.Module):
    """Fuse each noisy action with the sinusoidal time of its trajectory."""

    def __init__(self, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.action_proj = nn.Linear(action_dim, hidden_dim)
        self.fusion = build_mlp([2 * hidden_dim, hidden_dim, hidden_dim], activation=nn.SiLU, normalize=False)

        # GR00T uses sin then cos with a different frequency grid from the DiT time embedding.
        half_dim = hidden_dim // 2
        step = torch.log(torch.tensor(POS_ENCODING_BASE)) / half_dim
        self.register_buffer("frequencies", torch.exp(-step * torch.arange(half_dim)), persistent=False)

    def forward(self, actions: Tensor, timestep: Tensor) -> Tensor:
        action_features = self.action_proj(actions)

        # One flow time conditions every action in a trajectory.
        angles = timestep.float()[:, None] * self.frequencies
        time_features = torch.cat((angles.sin(), angles.cos()), dim=-1).to(action_features.dtype)
        time_features = time_features[:, None].expand_as(action_features)

        return self.fusion(torch.cat((action_features, time_features), dim=-1))


class AdaLayerNorm(nn.Module):
    """Modulate the pre-attention normalization with flow time."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.linear = nn.Linear(hidden_dim, 2 * hidden_dim)

    def forward(self, tokens: Tensor, time: Tensor) -> Tensor:
        scale, shift = self.linear(time).chunk(2, dim=-1)
        return modulate(self.norm(tokens), shift, scale)


class DiTBlock(nn.Module):
    """Attend to visual patches or to the state, queries and actions together."""

    def __init__(self, hidden_dim: int, n_head: int, mlp_ratio: float, dropout: float, vision_dim: int | None) -> None:
        super().__init__()
        self.norm1 = AdaLayerNorm(hidden_dim)

        self.attn: CrossAttention | Attention
        if vision_dim is not None:
            self.attn = CrossAttention(hidden_dim, n_head, qkv_bias=True, qk_norm=False, context_dim=vision_dim)
        else:
            self.attn = Attention(query_dim=hidden_dim, heads=n_head, dim_head=hidden_dim // n_head, bias=True)

        # GR00T drops the output projection and the residual update independently.
        self.proj_dropout = nn.Dropout(dropout)
        self.residual_dropout = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.ff = FeedForward(
            hidden_dim,
            inner_dim=int(mlp_ratio * hidden_dim),
            activation_fn="gelu-approximate",
            dropout=dropout,
            final_dropout=True,
        )

    def forward(self, tokens: Tensor, time: Tensor, visual_kv: KeyValue | None) -> Tensor:
        query = self.norm1(tokens, time)
        update = self.attn(query) if visual_kv is None else self.attn(query, visual_kv)
        tokens = tokens + self.residual_dropout(self.proj_dropout(update))
        return tokens + self.ff(self.norm2(tokens))


class GR00TDiT(nn.Module):
    """Alternate cross- and self-attention, then predict velocity at the action positions."""

    def __init__(
        self,
        horizon: int,
        action_dim: int,
        vision_dim: int,
        state_dim: int | None,
        hidden_dim: int,
        n_layers: int,
        n_head: int,
        mlp_ratio: float,
        dropout: float,
        num_future_tokens: int,
        state_dropout_prob: float,
    ) -> None:
        super().__init__()
        if n_layers < 2:
            raise ValueError("GR00T requires a self-attention block to mix prefix and action tokens")
        if hidden_dim % n_head:
            raise ValueError("hidden_dim must be divisible by n_head")

        self.action_shape = (horizon, action_dim)
        if state_dim is None:
            self.state_encoder = None
        else:
            self.state_encoder = StateEncoder(
                state_dim,
                out_dim=hidden_dim,
                n_obs_steps=1,
                state_dropout_prob=state_dropout_prob,
                hidden_dim=vision_dim,
            )

        self.future_tokens = nn.Parameter(torch.empty(1, num_future_tokens, hidden_dim))
        self.action_encoder = ActionEncoder(action_dim, hidden_dim)
        self.position_embedding = nn.Parameter(torch.empty(1, horizon, hidden_dim))
        nn.init.normal_(self.future_tokens, std=WEIGHT_INIT_STD)
        nn.init.normal_(self.position_embedding, std=WEIGHT_INIT_STD)

        self.timestep_encoder = nn.Sequential(
            Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=1), TimestepEmbedding(256, hidden_dim)
        )

        # Even layers read visual patches, odd layers mix state and action tokens.
        self.blocks = nn.ModuleList(
            DiTBlock(
                hidden_dim,
                n_head,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                vision_dim=vision_dim if layer_idx % 2 == 0 else None,
            )
            for layer_idx in range(n_layers)
        )

        self.norm_out = nn.LayerNorm(hidden_dim, eps=1e-6, elementwise_affine=False)
        self.modulation = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.proj_out = nn.Linear(hidden_dim, hidden_dim)
        self.action_decoder = build_mlp([hidden_dim, vision_dim, action_dim], activation=nn.ReLU, normalize=False)

    def prepare_condition(
        self, visual_tokens: Tensor, state: Tensor | None, action_repeat: int = 1
    ) -> tuple[Tensor, VisualKV]:
        """Share each layer's visual keys and values across noisy copies and Euler steps."""
        num_trajectories = len(visual_tokens) * action_repeat
        prefix = self.future_tokens.expand(num_trajectories, -1, -1)
        if self.state_encoder is not None:
            # Encode once so all noisy copies of an observation share its state dropout mask.
            state_token = self.state_encoder(state)
            if action_repeat > 1:
                state_token = state_token.repeat_interleave(action_repeat, dim=0)
            prefix = torch.cat((state_token, prefix), dim=1)

        # None keeps self-attention blocks aligned with their position in the stack.
        visual_kv = tuple(
            block.attn.prepare_kv(visual_tokens) if isinstance(block.attn, CrossAttention) else None
            for block in self.blocks
        )
        return prefix, visual_kv

    def forward(self, actions: Tensor, timestep: Tensor, prefix: Tensor, visual_kv: VisualKV) -> Tensor:
        # Token order is [optional state | learned future queries | noisy actions].
        action_tokens = self.action_encoder(actions, timestep) + self.position_embedding
        tokens = torch.cat((prefix, action_tokens), dim=1)
        time = F.silu(self.timestep_encoder(timestep))[:, None]

        for block, kv in zip(self.blocks, visual_kv):
            tokens = block(tokens, time, kv)

        # The output head packs shift before scale, opposite to the attention blocks.
        shift, scale = self.modulation(time).chunk(2, dim=-1)
        action_tokens = tokens[:, -actions.size(1) :]
        action_tokens = modulate(self.norm_out(action_tokens), shift, scale)
        return self.action_decoder(self.proj_out(action_tokens))
