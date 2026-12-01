"""SAT joint-trajectory tokens and action-coordinate velocity readout."""

from typing import Literal

import torch
from timm.layers import RmsNorm
from torch import nn
from torch.nn import functional as F

from .modules import initialize_linear

JointMapping = Literal["legacy", "xarm7_xhand"]
ReadoutType = Literal["baseline", "flow_time"]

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


class SATReadout(nn.Module):
    def __init__(self, hidden_dim: int, horizon: int) -> None:
        super().__init__()
        self.norm = RmsNorm(hidden_dim, eps=1e-6)
        self.hidden = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.GELU(approximate="tanh")
        self.output = nn.Linear(hidden_dim, horizon)
        self.apply(initialize_linear)
        nn.init.zeros_(self.output.weight)

    def forward(self, tokens: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        return self.output(self.activation(self.hidden(self.norm(tokens))))


class SATFlowTimeReadout(nn.Module):
    def __init__(self, hidden_dim: int, horizon: int, time_dim: int) -> None:
        super().__init__()
        self.norm_scale = hidden_dim ** 0.5
        self.norm_gain = nn.Parameter(torch.ones(1))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, 2 * hidden_dim))
        self.output = nn.Linear(hidden_dim, horizon)
        for projection in (self.modulation[1], self.output):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def forward(self, tokens: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        normalized = F.normalize(tokens, dim=-1) * self.norm_scale * self.norm_gain
        # SAT cd7c0a8 passes the first chunk to the multiplicative argument of modulate.
        scale_delta, shift = self.modulation(time_embedding).chunk(2, dim=-1)
        return self.output(normalized * (1 + scale_delta.unsqueeze(1)) + shift.unsqueeze(1))


class SATActionIO(nn.Module):
    def __init__(
        self, horizon: int, hidden_dim: int, *, joint_mapping: JointMapping, readout: ReadoutType, time_dim: int,
    ) -> None:
        super().__init__()
        if joint_mapping == "legacy":
            robot_ids = [0] * 7 + [1] * 12
            joint_ids = [*range(7), *range(12)]
        elif joint_mapping == "xarm7_xhand":
            robot_ids = [robot for _, robot, _ in XARM7_XHAND_JOINTS]
            joint_ids = [joint for _, _, joint in XARM7_XHAND_JOINTS]
        else:
            raise ValueError(f"Unknown SAT joint_mapping: {joint_mapping!r}")

        self.x_embedder = nn.Sequential(
            nn.Linear(horizon, 64), nn.Mish(), nn.Linear(64, hidden_dim // 2),
        )
        self.robot_embed = nn.Embedding(max(robot_ids) + 1, hidden_dim // 4)
        self.joint_embed = nn.Embedding(max(joint_ids) + 1, hidden_dim // 4)
        self.register_buffer("robot_ids", torch.tensor(robot_ids), persistent=False)
        self.register_buffer("joint_ids", torch.tensor(joint_ids), persistent=False)
        self.x_embedder.apply(initialize_linear)
        self.final_layer: SATReadout | SATFlowTimeReadout
        if readout == "baseline":
            self.final_layer = SATReadout(hidden_dim, horizon)
        elif readout == "flow_time":
            self.final_layer = SATFlowTimeReadout(hidden_dim, horizon, time_dim)
        else:
            raise ValueError(f"Unknown SAT readout: {readout!r}")

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        trajectory = self.x_embedder(x.transpose(1, 2))
        descriptor = torch.cat((
            self.robot_embed(self.robot_ids), self.joint_embed(self.joint_ids),
        ), dim=-1)
        descriptor = descriptor.to(trajectory.dtype).expand(x.shape[0], -1, -1)
        return torch.cat((trajectory, descriptor), dim=-1)

    def decode_velocity(self, tokens: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        return self.final_layer(tokens, time_embedding).transpose(1, 2)
