"""DiT-X backbones for single-time and consistency flow matching."""

import torch
from timm.layers import GELUTanh, Mlp, RmsNorm
from torch import nn
from torch.nn import functional as F

from dexmani_policy.agents.embeddings import FlowTimestepEmbedding, TimestepMLP, add_temporal_embedding
from dexmani_policy.agents.layers import WEIGHT_INIT_STD, initialize_linear, modulate
from dexmani_policy.common.actions import arm_hand_dims


def grouped_cross_attention(query, context_kv, q_norm):
    """Attend all R action sequences of an observation to one set of keys and values."""
    k, v = context_kv
    batch, heads, _, head_dim = k.shape
    # Split the batch before joining repeats and tokens so windows never cross samples.
    q = query.unflatten(0, (batch, -1)).flatten(1, 2)
    q = q.unflatten(-1, (heads, head_dim)).transpose(1, 2)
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
        kv = self.kv(context).unflatten(-1, (2, self.num_heads, self.head_dim))
        k, v = kv.transpose(1, 3).unbind(2)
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
        self.mlp = Mlp(hidden_size, int(hidden_size * mlp_ratio), act_layer=GELUTanh)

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


class VelocityHead(nn.Sequential):
    def __init__(self, hidden_size, output_dim):
        super().__init__()
        self.norm_final = RmsNorm(hidden_size, eps=1e-6)
        self.ffn_final = Mlp(hidden_size, out_features=output_dim, act_layer=GELUTanh)


class ArmHandTokens(nn.Module):
    """Arm/hand temporal tokens for DeCAL-style factorized flow matching."""

    def __init__(self, horizon: int, hidden_dim: int, action_dim: int) -> None:
        super().__init__()
        arm_dim, hand_dim = arm_hand_dims(action_dim)
        self.arm_embedder = nn.Linear(arm_dim, hidden_dim)
        self.hand_embedder = nn.Linear(hand_dim, hidden_dim)
        self.time_pos_embed = nn.Parameter(torch.empty(1, horizon, hidden_dim))
        self.arm_head = VelocityHead(hidden_dim, arm_dim)
        self.hand_head = VelocityHead(hidden_dim, hand_dim)
        self.apply(initialize_linear)
        nn.init.normal_(self.arm_embedder.weight, std=WEIGHT_INIT_STD)
        nn.init.normal_(self.hand_embedder.weight, std=WEIGHT_INIT_STD)
        nn.init.normal_(self.time_pos_embed, std=WEIGHT_INIT_STD)
        nn.init.zeros_(self.arm_head.ffn_final.fc2.weight)
        nn.init.zeros_(self.hand_head.ffn_final.fc2.weight)

    def embed_actions(self, x: torch.Tensor) -> torch.Tensor:
        arm, hand = x.split((self.arm_embedder.in_features, self.hand_embedder.in_features), dim=-1)
        arm, hand = self.arm_embedder(arm), self.hand_embedder(hand)
        position = self.time_pos_embed[:, :x.shape[1]].to(arm.dtype)
        return torch.cat((arm + position, hand + position), dim=1)

    def decode_velocity(self, tokens: torch.Tensor) -> torch.Tensor:
        arm, hand = tokens.chunk(2, dim=1)
        return torch.cat((self.arm_head(arm), self.hand_head(hand)), dim=-1)


class DiTXBackbone(nn.Module):
    """Share observation conditioning across single-time and consistency flows."""

    def __init__(self, horizon, action_dim, hidden_dim, n_obs_steps, obs_token_dim, *, factorized=False):
        super().__init__()
        self.action_shape = (horizon, action_dim)
        self.action_io = ArmHandTokens(horizon, hidden_dim, action_dim) if factorized else None
        if self.action_io is None:
            self.input_embedder = nn.Linear(action_dim, hidden_dim)
            self.input_pos_embed = nn.Parameter(torch.zeros(1, horizon, hidden_dim))
        self.context_embedder = nn.Linear(obs_token_dim, hidden_dim)
        self.context_frame_pos_embed = nn.Parameter(torch.zeros(1, n_obs_steps, hidden_dim))

    def build_blocks(self, hidden_dim, n_layers, **block_config):
        self.adaln_modulation = AdaLNModulation(hidden_dim, n_layers)
        self.ditx_blocks = nn.ModuleList(DiTXBlock(hidden_dim, **block_config) for _ in range(n_layers))
        if self.action_io is None:
            self.final_layer = VelocityHead(hidden_dim, self.action_shape[1])

    def initialize_projections(self, *time_embedders):
        if self.action_io is None:
            nn.init.normal_(self.input_embedder.weight, std=WEIGHT_INIT_STD)
            nn.init.normal_(self.input_pos_embed, std=WEIGHT_INIT_STD)
            nn.init.zeros_(self.final_layer.ffn_final.fc2.weight)
        nn.init.normal_(self.context_embedder.weight, std=WEIGHT_INIT_STD)
        nn.init.zeros_(self.context_frame_pos_embed)
        for embedder in time_embedders:
            for layer in embedder.net:
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight, std=WEIGHT_INIT_STD)

    def context_kv(self, context):
        """Project one layer at a time during training. The ODE solver reuses all layers."""
        tokens = self.context_embedder(context)
        memory = add_temporal_embedding(tokens, self.context_frame_pos_embed)
        for block in self.ditx_blocks:
            yield block.cross_attn.prepare_kv(memory)

    def forward_blocks(self, x, modulations, context_kv):
        for block, modulation, kv in zip(self.ditx_blocks, modulations.unbind(1), context_kv):
            x = block(x, modulation, kv)
        return x

    def velocity(self, x, modulations, context_kv):
        if self.action_io is None:
            x = self.input_embedder(x)
            x = x + self.input_pos_embed[:, :x.shape[1]].to(x.dtype)
        else:
            x = self.action_io.embed_actions(x)
        x = self.forward_blocks(x, modulations, context_kv)
        return self.final_layer(x) if self.action_io is None else self.action_io.decode_velocity(x)


class DiTX(DiTXBackbone):
    def __init__(
        self, horizon: int, action_dim: int, n_obs_steps: int, obs_token_dim: int,
        hidden_dim: int, timestep_embed_dim: int, factorized: bool, **block_config,
    ) -> None:
        super().__init__(horizon, action_dim, hidden_dim, n_obs_steps, obs_token_dim, factorized=factorized)
        self.timestep_embedder = TimestepMLP(timestep_embed_dim, hidden_dim, embedding=FlowTimestepEmbedding)
        self.build_blocks(hidden_dim, **block_config)

        # ArmHandTokens initializes its own arm and hand heads.
        for module in self.children():
            if module is not self.action_io:
                module.apply(initialize_linear)
        for block in self.ditx_blocks:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            nn.init.zeros_(block.self_attn.in_proj_bias)
        nn.init.zeros_(self.adaln_modulation.projection.weight)
        self.initialize_projections(self.timestep_embedder)

    def time_condition(self, timestep):
        return self.adaln_modulation(self.timestep_embedder(timestep))

    def forward(self, x, timestep, context):
        return self.velocity(x, self.time_condition(timestep), self.context_kv(context))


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

        # Preserve ManiFlow's initialization order for seeded experiments.
        for block in self.ditx_blocks:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            nn.init.zeros_(block.self_attn.in_proj_bias)
            nn.init.xavier_uniform_(block.self_attn.out_proj.weight)

        self.apply(initialize_linear)
        nn.init.zeros_(self.adaln_modulation.projection.weight)
        self.initialize_projections(self.timestep_embedder, self.target_t_embedder)
        nn.init.normal_(self.timestep_and_target_t_fusion.weight, std=WEIGHT_INIT_STD)

    def time_condition(self, timestep, target_t):
        time = self.timestep_embedder(timestep)
        target = self.target_t_embedder(target_t)
        condition = self.timestep_and_target_t_fusion(torch.cat((time, target), dim=-1))
        return self.adaln_modulation(condition)

    def forward(self, x, timestep, target_t, context):
        return self.velocity(x, self.time_condition(timestep, target_t), self.context_kv(context))
