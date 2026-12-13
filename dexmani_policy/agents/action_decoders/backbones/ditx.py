"""DiT-X backbones for single-time and consistency flow matching."""

import torch
from timm.layers import GELUTanh, Mlp
from torch import nn
from torch.nn import functional as F

from .modules import (
    WEIGHT_INIT_STD,
    DiTXOutput,
    FactorizedActionIO,
    FlowTimestepEmbedding,
    TimestepMLP,
    add_temporal_embedding,
    batch_timesteps,
    initialize_linear,
    modulate,
)


def grouped_cross_attention(query, context_kv, q_norm):
    """Attend all R action sequences of an observation to one set of keys and values."""
    k, v = context_kv
    batch, heads, _, head_dim = k.shape
    q = query.reshape(batch, -1, heads, head_dim).transpose(1, 2)
    update = F.scaled_dot_product_attention(q_norm(q), k, v)
    return update.transpose(1, 2).reshape_as(query)


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias, qk_norm):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)

    def prepare_kv(self, context):
        batch, length, _ = context.shape
        kv = (
            self.kv(context)
            .reshape(batch, length, 2, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        k, v = kv.unbind(0)
        return self.k_norm(k), v

    def forward(self, x, context_kv):
        return self.proj(grouped_cross_attention(self.q(x), context_kv, self.q_norm))


class AdaLNModulation(nn.Module):
    def __init__(self, hidden_dim: int, n_layers: int):
        super().__init__()
        self.projection = nn.Linear(hidden_dim, n_layers * 9 * hidden_dim)
        self.layer_shape = (n_layers, 9, hidden_dim)

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        return self.projection(F.silu(condition)).unflatten(-1, self.layer_shape)


class DiTXBlock(nn.Module):
    def __init__(self, hidden_size, n_head, mlp_ratio, p_drop_attn, qkv_bias, qk_norm):
        super().__init__()
        # ManiFlow self-attention keeps biased QKV. QK options apply only to cross-attention.
        self.self_attn = nn.MultiheadAttention(hidden_size, n_head, batch_first=True, dropout=p_drop_attn)
        self.cross_attn = CrossAttention(hidden_size, n_head, qkv_bias, qk_norm)
        self.mlp = Mlp(
            in_features=hidden_size,
            hidden_features=int(hidden_size * mlp_ratio),
            act_layer=GELUTanh,
            drop=0.0,
        )

        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm3 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

    def forward(self, x, modulation, context_kv):
        (
            shift_msa, scale_msa, gate_msa,
            shift_cross, scale_cross, gate_cross,
            shift_mlp, scale_mlp, gate_mlp,
        ) = modulation.unsqueeze(1).unbind(dim=2)

        query = modulate(self.norm1(x), shift_msa, scale_msa)
        x = x + gate_msa * self.self_attn(query, query, query, need_weights=False)[0]
        query = modulate(self.norm2(x), shift_cross, scale_cross)
        x = x + gate_cross * self.cross_attn(query, context_kv)
        return x + gate_mlp * self.mlp(modulate(self.norm3(x), shift_mlp, scale_mlp))


class DiTXBackbone(nn.Module):
    """Share observation conditioning across single-time and consistency flows."""

    def __init__(self, horizon, action_dim, hidden_dim, n_obs_steps, obs_token_dim, *, factorized=False):
        super().__init__()
        self.action_shape = (horizon, action_dim)
        self.action_io = FactorizedActionIO(horizon, hidden_dim, action_dim) if factorized else None
        if self.action_io is None:
            self.input_embedder = nn.Linear(action_dim, hidden_dim)
            self.input_pos_embed = nn.Parameter(torch.zeros(1, horizon, hidden_dim))
        self.context_embedder = nn.Linear(obs_token_dim, hidden_dim)
        self.context_frame_pos_embed = nn.Parameter(torch.zeros(1, n_obs_steps, hidden_dim))

    def build_blocks(self, hidden_dim, n_layers, **block_config):
        self.adaln_modulation = AdaLNModulation(hidden_dim, n_layers)
        self.ditx_blocks = nn.ModuleList(DiTXBlock(hidden_dim, **block_config) for _ in range(n_layers))
        if self.action_io is None:
            self.final_layer = DiTXOutput(hidden_dim, self.action_shape[1])

    def embed_context(self, context):
        tokens = self.context_embedder(context)
        return add_temporal_embedding(tokens, self.context_frame_pos_embed.to(tokens.dtype))

    def prepare_context_kv(self, context):
        memory = self.embed_context(context)
        return tuple(block.cross_attn.prepare_kv(memory) for block in self.ditx_blocks)

    def forward_blocks(self, x, modulations, context, context_kv):
        memory = self.embed_context(context) if context_kv is None else None
        for index, (block, modulation) in enumerate(zip(self.ditx_blocks, modulations.unbind(1))):
            kv = block.cross_attn.prepare_kv(memory) if context_kv is None else context_kv[index]
            x = block(x, modulation, kv)
        return x


class DiTX(DiTXBackbone):
    def __init__(
        self, horizon: int, action_dim: int, n_obs_steps: int, obs_token_dim: int,
        hidden_dim: int, timestep_embed_dim: int, factorized: bool, **block_config,
    ) -> None:
        super().__init__(horizon, action_dim, hidden_dim, n_obs_steps, obs_token_dim, factorized=factorized)
        self.timestep_embedder = TimestepMLP(
            timestep_embed_dim, hidden_dim, embedding=FlowTimestepEmbedding(timestep_embed_dim),
        )
        self.build_blocks(hidden_dim, **block_config)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        # Action I/O owns its initialization, including the zero velocity head.
        for module in self.children():
            if module is not self.action_io:
                module.apply(initialize_linear)
        for block in self.ditx_blocks:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            nn.init.zeros_(block.self_attn.in_proj_bias)
        nn.init.zeros_(self.adaln_modulation.projection.weight)

        if self.action_io is None:
            nn.init.normal_(self.input_embedder.weight, std=WEIGHT_INIT_STD)
            nn.init.normal_(self.input_pos_embed, std=WEIGHT_INIT_STD)
        nn.init.normal_(self.context_embedder.weight, std=WEIGHT_INIT_STD)
        nn.init.zeros_(self.context_frame_pos_embed)
        for layer in self.timestep_embedder.net:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=WEIGHT_INIT_STD)
        if self.action_io is None:
            nn.init.zeros_(self.final_layer.ffn_final.fc2.weight)

    def forward(
        self, x: torch.Tensor, timestep, context: torch.Tensor, *, context_kv=None, action_repeat=1,
    ) -> torch.Tensor:
        if context.shape[0] * action_repeat != x.shape[0]:
            raise ValueError("action batch size must equal context batch size times action_repeat")
        time = self.timestep_embedder(batch_timesteps(timestep, x, dtype=torch.float32))
        modulations = self.adaln_modulation(time)
        if self.action_io is None:
            x = self.input_embedder(x)
            x = x + self.input_pos_embed[:, :x.shape[1]].to(dtype=x.dtype)
        else:
            x = self.action_io.encode(x)
        x = self.forward_blocks(x, modulations, context, context_kv)
        if self.action_io is None:
            return self.final_layer(x)
        return self.action_io.decode_velocity(x)


class ConsistencyDiTX(DiTXBackbone):
    def __init__(
        self, horizon: int, action_dim: int, n_obs_steps: int, obs_token_dim: int,
        hidden_dim: int, timestep_embed_dim: int, target_t_embed_dim: int, **block_config,
    ) -> None:
        super().__init__(horizon, action_dim, hidden_dim, n_obs_steps, obs_token_dim)
        self.timestep_embedder = TimestepMLP(timestep_embed_dim, hidden_dim)
        self.target_t_embedder = TimestepMLP(target_t_embed_dim, hidden_dim)
        self.timestep_and_target_t_fusion = nn.Linear(hidden_dim * 2, hidden_dim)
        self.build_blocks(hidden_dim, **block_config)
        self.initialize_weights()

    def initialize_weights(self):
        for block in self.ditx_blocks:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            nn.init.zeros_(block.self_attn.in_proj_bias)
            nn.init.xavier_uniform_(block.self_attn.out_proj.weight)

        self.apply(initialize_linear)

        nn.init.zeros_(self.adaln_modulation.projection.weight)

        nn.init.normal_(self.input_embedder.weight, std=WEIGHT_INIT_STD)
        nn.init.normal_(self.input_pos_embed, std=WEIGHT_INIT_STD)

        nn.init.normal_(self.context_embedder.weight, std=WEIGHT_INIT_STD)
        nn.init.zeros_(self.context_frame_pos_embed)

        for encoder in (self.timestep_embedder, self.target_t_embedder):
            for layer in encoder.net:
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight, std=WEIGHT_INIT_STD)

        nn.init.normal_(self.timestep_and_target_t_fusion.weight, std=WEIGHT_INIT_STD)

        nn.init.zeros_(self.final_layer.ffn_final.fc2.weight)

    def forward(self, x, timestep, target_t, context, *, context_kv=None):
        x = self.input_embedder(x)
        x = x + self.input_pos_embed.to(dtype=x.dtype)

        time = self.timestep_embedder(batch_timesteps(timestep, x))
        target = self.target_t_embedder(batch_timesteps(target_t, x))
        condition = self.timestep_and_target_t_fusion(torch.cat((time, target), dim=-1))
        modulations = self.adaln_modulation(condition)
        x = self.forward_blocks(x, modulations, context, context_kv)
        return self.final_layer(x)
