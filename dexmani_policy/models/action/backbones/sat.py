"""SAT action backbone adapted from XiaohanLei/SAT at cd7c0a8877d6090a9a85ebee0ceca961830b3654."""

import math
from collections.abc import Iterable, Iterator, Sequence

import torch
from einops import rearrange, repeat
from timm.layers import GELUTanh, Mlp
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.common.validation import positive_int
from dexmani_policy.models.action.backbones.transformer import ActionTransformer, KeyValue
from dexmani_policy.models.embeddings import POS_ENCODING_BASE
from dexmani_policy.models.layers import initialize_linear, merge_heads, modulate, split_projections

# (robot type, joint role) in simulator action order. Roles 57 to 64 extend SAT.
# fmt: off
XARM7_XHAND_JOINTS = (
    (10, 37), (10, 38), (10, 57), (10, 39), (10, 40), (10, 41), (10, 42),  # xArm7, J3 is the extra swivel
    (11, 58), (11, 3), (11, 4),  # Thumb base, MCP, IP
    (11, 9), (11, 8), (11, 11),  # Index abduction, MCP, PIP
    (11, 16), (11, 19),  # Middle
    (11, 24), (11, 27),  # Ring
    (11, 32), (11, 35),  # Little
)

PANDA_EEF_ALLEGRO_JOINTS = (
    (3, 59), (3, 60), (3, 61), (3, 62), (3, 63), (3, 64),  # Wrist XYZ and rotation vector
    (1, 10), (1, 8), (1, 11), (1, 12),  # Index
    (1, 18), (1, 16), (1, 19), (1, 20),  # Middle
    (1, 26), (1, 24), (1, 27), (1, 28),  # Ring
    (1, 2), (1, 0), (1, 3), (1, 4),  # Thumb
)
# fmt: on


class SATTimestepEmbedding(nn.Module):
    """SAT uses cosine first and a fixed Fourier width of 256."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        freq_idx = torch.arange(128, dtype=torch.float32, device="cpu")
        frequencies = torch.exp(-math.log(POS_ENCODING_BASE) * freq_idx / 128)
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, t: Tensor) -> Tensor:
        angles = t[:, None].float() * self.frequencies
        return self.mlp(torch.cat((angles.cos(), angles.sin()), dim=-1))


class ScalarRMSNorm(nn.Module):
    """Normalize each joint token with one learned gain shared across channels."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scale = dim**0.5
        self.g = nn.Parameter(torch.ones(1))

    def forward(self, x: Tensor) -> Tensor:
        return F.normalize(x, dim=-1) * self.scale * self.g


class GatedJointAttention(nn.Module):
    """Attend to visual and joint tokens with a separate output gate per feature."""

    def __init__(self, dim: int, dim_head: int, heads: int, softclamp_value: float) -> None:
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        self.softclamp_value = softclamp_value
        dim_inner = dim_head * heads

        self.rmsnorm = nn.RMSNorm(dim)
        self.to_kv = nn.Linear(dim, 2 * dim_inner, bias=False)
        self.to_actions_qkvg = nn.Linear(dim, 4 * dim_inner, bias=False)
        self.to_actions_out = nn.Linear(dim_inner, dim, bias=False)

    def prepare_kv(self, context: Tensor) -> KeyValue:
        key, value = split_projections(self.to_kv(self.rmsnorm(context)), self.heads, count=2)
        return key, value

    @staticmethod
    def join_context(memory: Tensor, action: Tensor) -> Tensor:
        if memory.shape[0] == action.shape[0]:
            return torch.cat((memory, action), dim=-2)

        # Each repeat sees the same observation tokens and only its own joint tokens.
        action = rearrange(action, "(b r) h n d -> b r h n d", b=memory.size(0))
        memory = repeat(memory, "b h n d -> b r h n d", r=action.size(1))
        return torch.cat((memory, action), dim=-2).flatten(0, 1)

    def forward(self, actions: Tensor, context_kv: KeyValue) -> Tensor:
        obs_k, obs_v = context_kv
        q, k, v, gate = split_projections(self.to_actions_qkvg(actions), self.heads, count=4)
        k = self.join_context(obs_k, k)
        v = self.join_context(obs_v, v)

        logits = (q * self.scale) @ k.transpose(-2, -1)
        if self.softclamp_value > 0:
            logits = (logits / self.softclamp_value).tanh() * self.softclamp_value
        out = (logits.softmax(dim=-1) @ v) * gate.sigmoid()
        return self.to_actions_out(merge_heads(out))


class SATBlock(nn.Module):
    """Condition joint attention and its feed-forward residual on the flow time."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, dim_head: int, softclamp_value: float) -> None:
        super().__init__()
        self.norm1 = ScalarRMSNorm(dim)
        self.attn = GatedJointAttention(dim, dim_head=dim_head, heads=num_heads, softclamp_value=softclamp_value)
        self.norm2 = ScalarRMSNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), act_layer=GELUTanh)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, actions: Tensor, modulation: Tensor, context_kv: KeyValue) -> Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.unsqueeze(1).chunk(6, dim=-1)
        actions = actions + gate_msa * self.attn(modulate(self.norm1(actions), shift_msa, scale_msa), context_kv)
        return actions + gate_mlp * self.mlp(modulate(self.norm2(actions), shift_mlp, scale_mlp))


class JointTrajectoryHead(nn.Module):
    """Map each joint token back to a full horizon of velocities."""

    def __init__(self, dim: int, out_dim: int) -> None:
        super().__init__()
        self.norm_final = ScalarRMSNorm(dim)
        self.linear = nn.Linear(dim, out_dim)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))

    def forward(self, x: Tensor, modulation: Tensor) -> Tensor:
        scale, shift = modulation.unsqueeze(1).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


class SATBackbone(ActionTransformer):
    """Use one token per action coordinate, with robot and joint identities shared across time."""

    def __init__(
        self,
        joints: Sequence[tuple[int, int]],
        horizon: int,
        hidden_dim: int,
        depth: int,
        num_heads: int,
        dim_head: int,
        mlp_ratio: float,
        softclamp_value: float,
    ) -> None:
        super().__init__()
        self.action_shape = (horizon, len(joints))
        positive_int(depth, "depth")
        self.register_buffer("joint_desc", torch.tensor(joints), persistent=False)

        traj_dim = hidden_dim // 2
        joint_dim = hidden_dim // 4
        self.x_embedder = nn.Sequential(nn.Linear(horizon, 64), nn.Mish(), nn.Linear(64, traj_dim))
        self.t_embedder = SATTimestepEmbedding(hidden_dim)
        self.robot_embed = nn.Embedding(100, joint_dim)
        self.joint_embed = nn.Embedding(100, joint_dim)

        self.blocks = nn.ModuleList(
            SATBlock(hidden_dim, num_heads, mlp_ratio=mlp_ratio, dim_head=dim_head, softclamp_value=softclamp_value)
            for _ in range(depth)
        )
        self.final_layer = JointTrajectoryHead(hidden_dim, horizon)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        self.apply(initialize_linear)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)

        for block in self.blocks:
            # Preserve the Xavier scale of the original observation QKV projection.
            kv = block.attn.to_kv
            dim_inner = kv.out_features // 2
            bound = math.sqrt(6 / (kv.in_features + 3 * dim_inner))
            nn.init.uniform_(kv.weight, -bound, bound)
            nn.init.zeros_(block.adaLN_modulation[-1].weight)

        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.linear.weight)

    def tokenize_actions(self, x: Tensor) -> Tensor:
        # Project the entire time axis into one feature vector per action coordinate.
        trajectories = self.x_embedder(x.transpose(1, 2))
        robot_features = self.robot_embed(self.joint_desc[:, 0]).expand(x.shape[0], -1, -1)
        joint_features = self.joint_embed(self.joint_desc[:, 1]).expand_as(robot_features)
        return torch.cat((trajectories, robot_features, joint_features), dim=-1)

    def iter_context_kv(self, context: Tensor) -> Iterator[KeyValue]:
        for block in self.blocks:
            yield block.attn.prepare_kv(context)

    def compute_time_modulation(self, timestep: Tensor) -> Tensor:
        # Six AdaLN vectors per block and two for the readout, batched across the ODE grid.
        t_embed = self.t_embedder(timestep)
        block_mods = [block.adaLN_modulation(t_embed) for block in self.blocks]
        return torch.cat([*block_mods, self.final_layer.adaLN_modulation(t_embed)], dim=-1)

    def forward_conditioned(self, x: Tensor, modulations: Tensor, context_kv: Iterable[KeyValue]) -> Tensor:
        action_tokens = self.tokenize_actions(x)
        *block_mods, readout_mod = modulations.split(6 * action_tokens.shape[-1], dim=-1)

        for block, modulation, kv in zip(self.blocks, block_mods, context_kv):
            action_tokens = block(action_tokens, modulation, kv)

        return self.final_layer(action_tokens, readout_mod).transpose(1, 2)
