"""Single-wrist and Allegro joint trajectories over non-overlapping time blocks."""

import torch
from torch import nn
from torch.nn import functional as F

from dexmani_policy.agents.embeddings import apply_rotary
from dexmani_policy.agents.encoders.rgb_point import RGBPointEncoder
from dexmani_policy.agents.layers import StateEncoder
from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.common.actions import validate_single_arm_dexjoco
from dexmani_policy.common.observations import CALIBRATED_POINT_CLOUD_FIELDS
from dexmani_policy.common.rotation import quaternion_to_rotvec


class HanToken(Policy):
    required_identity_fields = CALIBRATED_POINT_CLOUD_FIELDS
    supported_action_keys = ("action_rotvec",)
    mask_action_padding = True

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        validate_single_arm_dexjoco(action_dim, encoder)
        if decoder["num_inference_steps"] != 1:
            raise ValueError("HanToken requires num_inference_steps=1")
        obs_encoder = HanTokenEncoder(n_obs_steps, backbone["hidden_dim"], **encoder)
        action_decoder = HanTokenBackbone(horizon - (n_obs_steps - 1), **backbone)
        super().__init__(obs_encoder, action_decoder, horizon, n_obs_steps, center_rotvec=center_rotvec)

    def preprocess_obs(self, obs_dict: dict) -> dict:
        frames = super().preprocess_obs(obs_dict)
        raw_hand = obs_dict["proprio"][..., 7:].flatten(0, 1)
        hand = self.normalizer["action"].normalize(raw_hand, channels=slice(6, None))
        frames["proprio"] = torch.cat((frames["proprio"][:, :7], hand), dim=-1)
        return frames

    def predict_normalized(self, obs_dict: dict) -> torch.Tensor:
        proprio = obs_dict["proprio"][:, -1]
        rotvec = quaternion_to_rotvec(proprio[:, 3:7])
        current = self.encode_actions(torch.cat((proprio[:, :3], rotvec, proprio[:, 7:]), dim=-1))
        return self.action_decoder(self.encode_obs(obs_dict), current)

    def loss_weight(self, batch: dict) -> int:
        return int(batch["action_valid"][:, self.action_start_index:].sum())

    def forward(self, batch: dict, *, log_metrics: bool = True) -> tuple[torch.Tensor, dict]:
        prediction = self.predict_normalized(batch["obs"])
        target = self.encode_actions(batch["action"][:, self.action_start_index:])
        valid = batch["action_valid"][:, self.action_start_index:]
        error = (prediction.float() - target.float()).abs()
        count = valid.sum()

        def masked_mean(values):
            return (values.mean(dim=-1) * valid).sum() / count

        loss = masked_mean(error)
        metrics = {}
        if log_metrics:
            metrics = {
                "loss": loss.detach(), "loss_arm": masked_mean(error[..., :6].detach()),
                "loss_hand": masked_mean(error[..., 6:].detach()),
            }
        return loss, metrics

    @torch.no_grad()
    def predict_action(
        self, obs_dict: dict, *, generator: torch.Generator | None = None,
        rtc_prefix: torch.Tensor | None = None, delay_steps: int = 0, rtc_guidance_cap: float = 0.0,
    ) -> torch.Tensor:
        if rtc_prefix is not None or delay_steps or rtc_guidance_cap:
            raise NotImplementedError("HanToken does not support RTC")
        return self.decode_actions(self.predict_normalized(obs_dict))

    def compile_backbone(self, **compile_kwargs) -> None:
        self.action_decoder.compile(**compile_kwargs)


class ArmHandStateEncoder(nn.Module):
    def __init__(self, state_dim: int, out_dim: int) -> None:
        super().__init__()
        self.arm = StateEncoder(7, out_dim)
        self.hand = StateEncoder(state_dim - 7, out_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.arm(state[..., :7]) + self.hand(state[..., 7:])


class HanTokenEncoder(RGBPointEncoder):
    state_encoder_class = ArmHandStateEncoder

    def __init__(self, n_obs_steps: int, hidden_dim: int, **encoder) -> None:
        super().__init__(n_obs_steps=n_obs_steps, **encoder)
        self.projection = nn.Linear(self.out_dim, hidden_dim)
        self.out_dim = hidden_dim
        self.frame_embedding = nn.Parameter(torch.zeros(n_obs_steps, 1, hidden_dim))

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = self.projection(super().forward(obs))
        frames = tokens.unflatten(1, (self.n_obs_steps, -1))
        return (frames + self.frame_embedding.to(tokens.dtype)).flatten(1, 2)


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
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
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
        time = torch.arange(self.num_blocks).repeat(17)
        positions = torch.cat((anatomy, time[:, None]), dim=-1)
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
        actions = torch.cat((wrist.unsqueeze(1), hand), dim=1).flatten(1, 2)
        for block in self.blocks:
            actions = block(actions, obs, self.cos, self.sin)

        wrist = self.wrist_readout(actions[:, :self.num_blocks]).reshape(current.size(0), -1, 6)
        hand = actions[:, self.num_blocks:].unflatten(1, (16, self.num_blocks))
        hand = self.hand_readout(hand).flatten(2, 3).transpose(1, 2)
        return torch.cat((wrist, hand), dim=-1)
