"""DiT-X over action tokens with cross-attention to the observation history."""

from collections.abc import Iterable, Iterator
from typing import Any

import torch
from timm.layers import GELUTanh, Mlp, RmsNorm
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.models.action.backbones.transformer import ActionTransformer, CrossAttention, KeyValue
from dexmani_policy.models.embeddings import FlowTimePosEmb, TimestepEncoder, add_frame_pos_emb
from dexmani_policy.models.layers import WEIGHT_INIT_STD, initialize_linear, modulate


class AdaLNModulation(nn.Module):
    """Compute shift, scale and gate for all three branches of every DiT-X block."""

    def __init__(self, hidden_dim: int, n_layers: int) -> None:
        super().__init__()
        self.projection = nn.Linear(hidden_dim, n_layers * 9 * hidden_dim)
        self.layer_shape = (n_layers, 9, hidden_dim)

    def forward(self, condition: Tensor) -> Tensor:
        modulations = self.projection(F.silu(condition))
        return modulations.unflatten(-1, self.layer_shape)


class DiTXBlock(nn.Module):
    """Modulate the self-attention, cross-attention and MLP residuals with flow time."""

    def __init__(
        self, hidden_size: int, n_head: int, mlp_ratio: float, p_drop_attn: float, qkv_bias: bool, qk_norm: bool
    ) -> None:
        super().__init__()
        # QK options apply only to cross-attention. Self-attention keeps biased QKV.
        self.self_attn = nn.MultiheadAttention(hidden_size, n_head, batch_first=True, dropout=p_drop_attn)
        self.cross_attn = CrossAttention(hidden_size, n_head, qkv_bias=qkv_bias, qk_norm=qk_norm)
        self.mlp = Mlp(hidden_size, int(hidden_size * mlp_ratio), act_layer=GELUTanh)

        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm3 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

    def forward(self, x: Tensor, modulation: Tensor, context_kv: KeyValue) -> Tensor:
        params = modulation.unsqueeze(1).unbind(dim=2)
        shift_sa, scale_sa, gate_sa, shift_ca, scale_ca, gate_ca, shift_mlp, scale_mlp, gate_mlp = params

        tokens = modulate(self.norm1(x), shift_sa, scale_sa)
        attended, _ = self.self_attn(tokens, tokens, tokens, need_weights=False)
        x = x + gate_sa * attended

        query = modulate(self.norm2(x), shift_ca, scale_ca)
        x = x + gate_ca * self.cross_attn(query, context_kv)

        hidden = modulate(self.norm3(x), shift_mlp, scale_mlp)
        return x + gate_mlp * self.mlp(hidden)


class DiTXFinalLayer(nn.Sequential):
    """Project each token to the corresponding action dimensions."""

    def __init__(self, hidden_size: int, output_dim: int) -> None:
        super().__init__()
        self.norm_final = RmsNorm(hidden_size, eps=1e-6)
        self.ffn_final = Mlp(hidden_size, out_features=output_dim, act_layer=GELUTanh)


class ArmHandTokens(nn.Module):
    """Separate temporal tokens for arm and hand actions."""

    def __init__(self, horizon: int, hidden_dim: int, arm_dim: int, hand_dim: int) -> None:
        super().__init__()
        self.arm_embedder = nn.Linear(arm_dim, hidden_dim)
        self.hand_embedder = nn.Linear(hand_dim, hidden_dim)
        self.time_pos_embed = nn.Parameter(torch.empty(1, horizon, hidden_dim))
        self.arm_head = DiTXFinalLayer(hidden_dim, arm_dim)
        self.hand_head = DiTXFinalLayer(hidden_dim, hand_dim)

        self.apply(initialize_linear)
        nn.init.normal_(self.arm_embedder.weight, std=WEIGHT_INIT_STD)
        nn.init.normal_(self.hand_embedder.weight, std=WEIGHT_INIT_STD)
        nn.init.normal_(self.time_pos_embed, std=WEIGHT_INIT_STD)
        nn.init.zeros_(self.arm_head.ffn_final.fc2.weight)
        nn.init.zeros_(self.hand_head.ffn_final.fc2.weight)

    def embed_actions(self, x: Tensor) -> Tensor:
        arm, hand = x.split((self.arm_embedder.in_features, self.hand_embedder.in_features), dim=-1)
        arm_tokens = self.arm_embedder(arm)
        hand_tokens = self.hand_embedder(hand)

        # Both halves of [arm_1 ... arm_H, hand_1 ... hand_H] use the same time positions.
        position = self.time_pos_embed[:, : x.shape[1]].to(arm_tokens.dtype)
        return torch.cat((arm_tokens + position, hand_tokens + position), dim=1)

    def decode_tokens(self, tokens: Tensor) -> Tensor:
        arm_tokens, hand_tokens = tokens.chunk(2, dim=1)
        return torch.cat((self.arm_head(arm_tokens), self.hand_head(hand_tokens)), dim=-1)


class DiTXBackbone(ActionTransformer):
    """Encode actions and observation history for single-time and two-time DiT-X."""

    def __init__(
        self,
        horizon: int,
        action_dim: int,
        hidden_dim: int,
        n_obs_steps: int,
        obs_token_dim: int,
        *,
        arm_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.action_shape = (horizon, action_dim)
        if arm_dim is None:
            self.action_io = None
            self.input_embedder = nn.Linear(action_dim, hidden_dim)
            self.input_pos_embed = nn.Parameter(torch.empty(1, horizon, hidden_dim))
        else:
            self.action_io = ArmHandTokens(horizon, hidden_dim, arm_dim=arm_dim, hand_dim=action_dim - arm_dim)

        self.context_embedder = nn.Linear(obs_token_dim, hidden_dim)
        self.context_frame_pos_embed = nn.Parameter(torch.zeros(1, n_obs_steps, hidden_dim))

    def build_blocks(self, hidden_dim: int, n_layers: int, **block_config: Any) -> None:
        self.adaln_modulation = AdaLNModulation(hidden_dim, n_layers)
        self.ditx_blocks = nn.ModuleList(DiTXBlock(hidden_dim, **block_config) for _ in range(n_layers))
        if self.action_io is None:
            self.final_layer = DiTXFinalLayer(hidden_dim, self.action_shape[1])

    def initialize_projections(self, *time_embedders: TimestepEncoder) -> None:
        nn.init.zeros_(self.adaln_modulation.projection.weight)
        if self.action_io is None:
            nn.init.normal_(self.input_embedder.weight, std=WEIGHT_INIT_STD)
            nn.init.normal_(self.input_pos_embed, std=WEIGHT_INIT_STD)
            nn.init.zeros_(self.final_layer.ffn_final.fc2.weight)
        nn.init.normal_(self.context_embedder.weight, std=WEIGHT_INIT_STD)
        for embedder in time_embedders:
            nn.init.normal_(embedder.fc1.weight, std=WEIGHT_INIT_STD)
            nn.init.normal_(embedder.fc2.weight, std=WEIGHT_INIT_STD)

    def iter_context_kv(self, context: Tensor) -> Iterator[KeyValue]:
        """Project one layer at a time during training. The ODE solver reuses all layers."""
        obs_tokens = self.context_embedder(context)
        obs_tokens = add_frame_pos_emb(obs_tokens, self.context_frame_pos_embed)
        for block in self.ditx_blocks:
            yield block.cross_attn.prepare_kv(obs_tokens)

    def forward_conditioned(self, x: Tensor, modulations: Tensor, context_kv: Iterable[KeyValue]) -> Tensor:
        if self.action_io is None:
            tokens = self.input_embedder(x)
            position = self.input_pos_embed[:, : tokens.shape[1]].to(tokens.dtype)
            tokens = tokens + position
        else:
            tokens = self.action_io.embed_actions(x)

        block_mods = modulations.unbind(1)
        for block, modulation, kv in zip(self.ditx_blocks, block_mods, context_kv):
            tokens = block(tokens, modulation, kv)

        if self.action_io is None:
            return self.final_layer(tokens)
        return self.action_io.decode_tokens(tokens)


class DiTX(DiTXBackbone):
    """Predict a velocity at one flow time with joint or factorized arm and hand tokens."""

    def __init__(
        self,
        horizon: int,
        action_dim: int,
        n_obs_steps: int,
        obs_token_dim: int,
        hidden_dim: int,
        timestep_embed_dim: int,
        arm_dim: int | None = None,
        **block_config: Any,
    ) -> None:
        super().__init__(
            horizon, action_dim, hidden_dim, n_obs_steps=n_obs_steps, obs_token_dim=obs_token_dim, arm_dim=arm_dim
        )
        self.timestep_embedder = TimestepEncoder(timestep_embed_dim, hidden_dim, embedding=FlowTimePosEmb)
        self.build_blocks(hidden_dim, **block_config)

        # ArmHandTokens initializes its own arm and hand heads.
        for module in self.children():
            if module is not self.action_io:
                module.apply(initialize_linear)
        for block in self.ditx_blocks:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            nn.init.zeros_(block.self_attn.in_proj_bias)
        self.initialize_projections(self.timestep_embedder)

    def compute_time_modulation(self, timestep: Tensor) -> Tensor:
        return self.adaln_modulation(self.timestep_embedder(timestep))


class ConsistencyDiTX(DiTXBackbone):
    """Fuse the current and target time embeddings before modulating the shared DiT-X blocks."""

    def __init__(
        self,
        horizon: int,
        action_dim: int,
        n_obs_steps: int,
        obs_token_dim: int,
        hidden_dim: int,
        timestep_embed_dim: int,
        target_t_embed_dim: int,
        **block_config: Any,
    ) -> None:
        super().__init__(horizon, action_dim, hidden_dim, n_obs_steps=n_obs_steps, obs_token_dim=obs_token_dim)
        self.timestep_embedder = TimestepEncoder(timestep_embed_dim, hidden_dim)
        self.target_t_embedder = TimestepEncoder(target_t_embed_dim, hidden_dim)
        self.timestep_and_target_t_fusion = nn.Linear(hidden_dim * 2, hidden_dim)
        self.build_blocks(hidden_dim, **block_config)

        # Preserve ManiFlow's initialization order for seeded experiments.
        for block in self.ditx_blocks:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            nn.init.zeros_(block.self_attn.in_proj_bias)
            nn.init.xavier_uniform_(block.self_attn.out_proj.weight)

        self.apply(initialize_linear)
        self.initialize_projections(self.timestep_embedder, self.target_t_embedder)
        nn.init.normal_(self.timestep_and_target_t_fusion.weight, std=WEIGHT_INIT_STD)

    def compute_time_modulation(self, timestep: Tensor, target_t: Tensor) -> Tensor:
        t_embed = self.timestep_embedder(timestep)
        target_t_embed = self.target_t_embedder(target_t)
        time_pair = torch.cat((t_embed, target_t_embed), dim=-1)
        time_cond = self.timestep_and_target_t_fusion(time_pair)
        return self.adaln_modulation(time_cond)
