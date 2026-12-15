"""SAT action backbone adapted from XiaohanLei/SAT at cd7c0a8877d6090a9a85ebee0ceca961830b3654."""

import math

import torch
from timm.layers import GELUTanh, Mlp
from torch import nn
from torch.nn import functional as F

from dexmani_policy.common.observations import CALIBRATED_POINT_CLOUD_FIELDS
from dexmani_policy.common.validation import positive_int
from dexmani_policy.model.embeddings import POS_ENCODING_BASE
from dexmani_policy.model.flow_matching import RectifiedFlow
from dexmani_policy.model.layers import initialize_linear, modulate
from dexmani_policy.model.vision.pointnet import GlobalPointNet
from dexmani_policy.model.vision.rgb_point_encoder import RGBPointEncoder
from dexmani_policy.policy.base_policy import BasePolicy

# (robot type, joint role) in simulator action order. Roles 57–64 extend SAT.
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


class SATPolicy(BasePolicy):
    required_identity_fields = CALIBRATED_POINT_CLOUD_FIELDS
    supported_action_keys = ("action", "action_rotvec")
    decay_all_decoder_params = True  # SAT applies AdamW decay to the whole action backbone.

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        joints = PANDA_EEF_ALLEGRO_JOINTS if encoder["state_key"] == "proprio" else XARM7_XHAND_JOINTS
        if (horizon, action_dim) != (16, len(joints)):
            raise ValueError("SAT requires horizon=16 and actions matching the single-arm layout")

        obs_encoder = SATEncoder(n_obs_steps=n_obs_steps, out_dim=backbone["hidden_dim"], **encoder)
        model = SATBackbone(horizon=horizon, joints=joints, **backbone)
        action_decoder = RectifiedFlow(model, **decoder)
        super().__init__(obs_encoder, action_decoder, horizon, n_obs_steps, center_rotvec=center_rotvec)


class SATEncoder(nn.Module):
    """Adapt frame-major RGB-3D tokens to SAT's observation context."""

    def __init__(self, n_obs_steps, out_dim, global_scene_token, **rgb_point) -> None:
        super().__init__()
        self.encoder = RGBPointEncoder(n_obs_steps=n_obs_steps, **rgb_point)
        self.projection = nn.Linear(self.encoder.out_dim, out_dim)
        self.frame_embedding = nn.Parameter(torch.zeros(1, n_obs_steps, 1, out_dim))
        self.scene_pointnet = GlobalPointNet(3, out_dim) if global_scene_token else None

    @property
    def rgb_encoder(self):
        return self.encoder.rgb_encoder

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        frames = self.projection(self.encoder.encode_frames(obs))
        embedding = self.frame_embedding.to(frames.dtype)
        if self.scene_pointnet is not None:
            scene = self.scene_pointnet(obs["point_cloud"][..., :3])
            scene = scene.unflatten(0, frames.shape[:2])
            frames = torch.cat((scene.unsqueeze(2), frames), dim=2)
        return (frames + embedding).flatten(1, 2)


class SATTimestepEmbedding(nn.Module):
    """SAT uses cosine first and a fixed Fourier width of 256."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        frequency_index = torch.arange(128, dtype=torch.float32, device="cpu")
        frequencies = torch.exp(-math.log(POS_ENCODING_BASE) * frequency_index / 128)
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t[:, None].float() * self.frequencies
        return self.mlp(torch.cat((args.cos(), args.sin()), dim=-1))


class ScalarRMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** 0.5
        self.g = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.g


class GatedJointAttention(nn.Module):
    def __init__(self, dim, dim_head, heads, softclamp_value):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        self.dim_head = dim_head
        self.softclamp_value = softclamp_value
        dim_inner = dim_head * heads

        self.rmsnorm = nn.RMSNorm(dim)
        self.to_kv = nn.Linear(dim, 2 * dim_inner, bias=False)
        self.to_actions_qkvg = nn.Linear(dim, 4 * dim_inner, bias=False)
        self.to_actions_out = nn.Linear(dim_inner, dim, bias=False)

    def split_projections(self, x):
        # [batch, tokens, projections * heads * width] -> one [batch, heads, tokens, width] per projection.
        return x.unflatten(-1, (-1, self.heads, self.dim_head)).permute(2, 0, 3, 1, 4).unbind(0)

    def prepare_kv(self, context):
        return self.split_projections(self.to_kv(self.rmsnorm(context)))

    def join_context(self, memory, action):
        if memory.shape[0] == action.shape[0]:
            return torch.cat((memory, action), dim=-2)
        # Each repeat sees the same observation tokens and only its own joint tokens.
        action = action.unflatten(0, (memory.shape[0], -1))
        memory = memory[:, None].expand(-1, action.shape[1], -1, -1, -1)
        return torch.cat((memory, action), dim=-2).flatten(0, 1)

    def forward(self, actions, context_kv):
        mk, mv = context_kv
        aq, ak, av, ag = self.split_projections(self.to_actions_qkvg(actions))
        # These are the action rows of the upstream block-causal mask, all unmasked.
        k = self.join_context(mk, ak)
        v = self.join_context(mv, av)
        sim = (aq * self.scale) @ k.transpose(-2, -1)
        if self.softclamp_value > 0:
            sim = (sim / self.softclamp_value).tanh() * self.softclamp_value
        attn = sim.softmax(dim=-1)
        out = attn @ v
        out = out * ag.sigmoid()
        return self.to_actions_out(out.transpose(1, 2).flatten(2))


class SATBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, dim_head, softclamp_value):
        super().__init__()
        self.norm1 = ScalarRMSNorm(dim)
        self.attn = GatedJointAttention(dim, dim_head, num_heads, softclamp_value)
        self.norm2 = ScalarRMSNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), act_layer=GELUTanh)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, actions, modulation, context_kv):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.unsqueeze(1).chunk(6, dim=-1)
        actions = actions + gate_msa * self.attn(
            modulate(self.norm1(actions), shift_msa, scale_msa), context_kv,
        )
        return actions + gate_mlp * self.mlp(modulate(self.norm2(actions), shift_mlp, scale_mlp))


class JointTrajectoryHead(nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()
        self.norm_final = ScalarRMSNorm(dim)
        self.linear = nn.Linear(dim, out_dim)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))

    def forward(self, x, modulation):
        scale, shift = modulation.unsqueeze(1).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


class SATBackbone(nn.Module):
    def __init__(
        self, joints, horizon: int, hidden_dim: int, depth: int,
        num_heads: int, dim_head: int, mlp_ratio: float, softclamp_value: float,
    ) -> None:
        super().__init__()
        self.action_shape = (horizon, len(joints))
        positive_int(depth, "depth")
        self.register_buffer("joint_desc", torch.tensor(joints), persistent=False)

        trajectory_dim = hidden_dim // 2
        joint_embedding_dim = hidden_dim // 4
        self.x_embedder = nn.Sequential(
            nn.Linear(horizon, 64), nn.Mish(), nn.Linear(64, trajectory_dim),
        )
        self.t_embedder = SATTimestepEmbedding(hidden_dim)
        self.robot_embed = nn.Embedding(100, joint_embedding_dim)
        self.joint_embed = nn.Embedding(100, joint_embedding_dim)
        self.blocks = nn.ModuleList(
            SATBlock(hidden_dim, num_heads, mlp_ratio, dim_head, softclamp_value)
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
            bound = math.sqrt(6 / (kv.in_features + 3 * block.attn.heads * block.attn.dim_head))
            nn.init.uniform_(kv.weight, -bound, bound)
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.linear.weight)

    def tokenize_actions(self, x: torch.Tensor) -> torch.Tensor:
        trajectories = self.x_embedder(x.transpose(1, 2))
        robot = self.robot_embed(self.joint_desc[:, 0]).expand(x.shape[0], -1, -1)
        joint = self.joint_embed(self.joint_desc[:, 1]).expand_as(robot)
        return torch.cat((trajectories, robot, joint), dim=-1)

    def context_kv(self, context):
        for block in self.blocks:
            yield block.attn.prepare_kv(context)

    def time_condition(self, timestep):
        # Six AdaLN vectors per block and two for the readout, batched across the ODE grid.
        time = self.t_embedder(timestep)
        layers = [block.adaLN_modulation(time) for block in self.blocks]
        return torch.cat([*layers, self.final_layer.adaLN_modulation(time)], dim=-1)

    def velocity(self, x, modulations, context_kv):
        tokens = self.tokenize_actions(x)
        *layers, readout = modulations.split(6 * tokens.shape[-1], dim=-1)
        for block, modulation, kv in zip(self.blocks, layers, context_kv):
            tokens = block(tokens, modulation, kv)
        return self.final_layer(tokens, readout).transpose(1, 2)

    def forward(self, x, timestep, context):
        return self.velocity(x, self.time_condition(timestep), self.context_kv(context))
