"""SAT action backbone adapted from XiaohanLei/SAT at cd7c0a8877d6090a9a85ebee0ceca961830b3654."""

import math

import torch
from timm.layers import GELUTanh, Mlp
from torch import nn
from torch.nn import functional as F

# DexMani_Sim action order: (drive name, robot_id, joint_id), with action index and role.
# Robot types 10/11 and joint roles 57/58 extend the active upstream task tables.
XARM7_XHAND_JOINTS = (
    ("joint1", 10, 37),  # 0: xArm6 J1: base
    ("joint2", 10, 38),  # 1: xArm6 J2: shoulder pitch
    ("joint3", 10, 57),  # 2: Local: extra upper-arm swivel
    ("joint4", 10, 39),  # 3: xArm6 J3: elbow
    ("joint5", 10, 40),  # 4: xArm6 J4: forearm roll
    ("joint6", 10, 41),  # 5: xArm6 J5: wrist pitch
    ("joint7", 10, 42),  # 6: xArm6 J6: flange roll
    ("right_hand_thumb_bend_joint", 11, 58),  # 7: Local: thumb base, palm-frame -Z
    ("right_hand_thumb_rota_joint1", 11, 3),  # 8: Thumb MCP flexion
    ("right_hand_thumb_rota_joint2", 11, 4),  # 9: Thumb IP flexion
    ("right_hand_index_bend_joint", 11, 9),  # 10: Index MCP abduction/adduction
    ("right_hand_index_joint1", 11, 8),  # 11: Index MCP flexion
    ("right_hand_index_joint2", 11, 11),  # 12: Index PIP flexion
    ("right_hand_mid_joint1", 11, 16),  # 13: Middle MCP flexion
    ("right_hand_mid_joint2", 11, 19),  # 14: Middle PIP flexion
    ("right_hand_ring_joint1", 11, 24),  # 15: Ring MCP flexion
    ("right_hand_ring_joint2", 11, 27),  # 16: Ring PIP flexion
    ("right_hand_pinky_joint1", 11, 32),  # 17: Little MCP flexion
    ("right_hand_pinky_joint2", 11, 35),  # 18: Little PIP flexion
)


def modulate(x, scale, shift):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        half_dim = 128
        freqs = torch.exp(
            -math.log(10000)
            * torch.arange(half_dim, dtype=torch.float32, device="cpu")
            / half_dim
        )
        self.register_buffer("frequencies", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t[:, None].float() * self.frequencies
        return self.mlp(torch.cat((args.cos(), args.sin()), dim=-1))


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** 0.5
        self.g = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.g


class MultiModalAttention(nn.Module):
    def __init__(self, dim, dim_head=64, heads=8, softclamp_value=50.0):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        self.dim_head = dim_head
        self.softclamp_value = softclamp_value
        dim_inner = dim_head * heads

        self.rmsnorm = nn.RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, 3 * dim_inner, bias=False)
        self.to_actions_qkvg = nn.Linear(dim, 4 * dim_inner, bias=False)
        self.to_actions_out = nn.Linear(dim_inner, dim, bias=False)

    def split_heads(self, x):
        return x.unflatten(-1, (self.heads, self.dim_head)).transpose(1, 2)

    def context_keys_values(self, context):
        # Observation outputs never feed back into the blocks. Keep the upstream
        # QKV weights and project only the K and V rows used by action queries.
        kv_weight = self.to_qkv.weight[self.heads * self.dim_head :]
        key, value = F.linear(self.rmsnorm(context), kv_weight).chunk(2, dim=-1)
        return self.split_heads(key), self.split_heads(value)

    def forward(self, actions, context_kv):
        mk, mv = context_kv
        aq, ak, av, ag = (
            self.split_heads(x) for x in self.to_actions_qkvg(actions).chunk(4, dim=-1)
        )
        # These are the action rows of the upstream block-causal mask, all unmasked.
        k = torch.cat((mk, ak), dim=-2)
        v = torch.cat((mv, av), dim=-2)
        sim = torch.einsum("b h i d, b h j d -> b h i j", aq * self.scale, k)
        if self.softclamp_value > 0:
            sim = (sim / self.softclamp_value).tanh() * self.softclamp_value
        attn = sim.softmax(dim=-1)
        out = torch.einsum("b h i j, b h j d -> b h i d", attn, v)
        out = out * ag.sigmoid()
        return self.to_actions_out(out.transpose(1, 2).flatten(2))


class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, dim_head=64, softclamp_value=50.0):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = MultiModalAttention(dim, dim_head, num_heads, softclamp_value)
        self.norm2 = RMSNorm(dim)
        self.mlp = Mlp(
            in_features=dim, hidden_features=int(dim * mlp_ratio),
            act_layer=GELUTanh, drop=0,
        )
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, actions, time, context_kv):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(time).chunk(6, dim=-1)
        )
        actions = actions + gate_msa.unsqueeze(1) * self.attn(
            modulate(self.norm1(actions), scale_msa, shift_msa), context_kv,
        )
        return actions + gate_mlp.unsqueeze(1) * self.mlp(
            modulate(self.norm2(actions), scale_mlp, shift_mlp)
        )


class FinalLayer(nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()
        self.norm_final = RMSNorm(dim)
        self.linear = nn.Linear(dim, out_dim)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        # Upstream passes the first chunk to the multiplicative argument here.
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


class OfficialSATBackbone(nn.Module):
    def __init__(
        self, horizon: int = 16, global_cond_dim: int = 128, depth: int = 8,
        num_heads: int = 8, dim_head: int = 64, mlp_ratio: float = 4.0,
        softclamp_value: float = 50.0,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "joint_desc",
            torch.tensor([(robot, joint) for _, robot, joint in XARM7_XHAND_JOINTS]),
            persistent=False,
        )

        self.x_embedder = nn.Sequential(
            nn.Linear(horizon, 64), nn.Mish(), nn.Linear(64, global_cond_dim),
        )
        hidden_dim = 2 * global_cond_dim
        self.t_embedder = TimestepEmbedder(hidden_dim)
        self.robot_embed = nn.Embedding(100, global_cond_dim // 2)
        self.joint_embed = nn.Embedding(100, global_cond_dim // 2)
        self.blocks = nn.ModuleList(
            DiTBlock(hidden_dim, num_heads, mlp_ratio, dim_head, softclamp_value)
            for _ in range(depth)
        )
        self.final_layer = FinalLayer(hidden_dim, horizon)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        def basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.apply(basic_init)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def tokenize_actions(self, x: torch.Tensor) -> torch.Tensor:
        trajectories = x.transpose(1, 2)
        robot_embeds = self.robot_embed(self.joint_desc[:, 0])
        joint_embeds = self.joint_embed(self.joint_desc[:, 1])
        descriptor = torch.cat((robot_embeds, joint_embeds), dim=-1).expand(x.shape[0], -1, -1)
        return torch.cat((self.x_embedder(trajectories), descriptor), dim=-1)

    def prepare_context_kv(self, context):
        return tuple(block.attn.context_keys_values(context) for block in self.blocks)

    def forward(
        self, x: torch.Tensor, timestep: torch.Tensor, context: torch.Tensor, *,
        shuffle: bool = False, context_kv=None,
    ) -> torch.Tensor:
        tokens = self.tokenize_actions(x)
        permutation = None
        if shuffle:
            batch_size, joint_count = tokens.shape[:2]
            # Ranking distinct random values within each row yields independent joint permutations.
            ranks = torch.randperm(batch_size * joint_count, device=x.device)
            permutation = ranks.view(batch_size, joint_count).argsort(dim=1)
            tokens = tokens.gather(1, permutation.unsqueeze(-1).expand_as(tokens))

        time = self.t_embedder(timestep)
        if context_kv is not None and (self.training or torch.is_grad_enabled()):
            context_kv = None
        for layer, block in enumerate(self.blocks):
            kv = block.attn.context_keys_values(context) if context_kv is None else context_kv[layer]
            tokens = block(tokens, time, kv)

        velocity = self.final_layer(tokens, time).transpose(1, 2)
        if permutation is not None:
            joint_index = permutation.unsqueeze(1).expand_as(velocity)
            velocity = torch.empty_like(velocity).scatter_(2, joint_index, velocity)
        return velocity
