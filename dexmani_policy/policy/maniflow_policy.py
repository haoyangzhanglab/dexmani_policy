"""ManiFlow with a two-time velocity field and an EMA teacher."""

import torch
from torch import nn
from torch.nn import functional as F

from dexmani_policy.model.ditx import DiTXBackbone
from dexmani_policy.model.embeddings import TimestepMLP
from dexmani_policy.model.flow_matching import FlowDecoder, interpolate_flow, sample_flow_time
from dexmani_policy.model.layers import WEIGHT_INIT_STD, StateEncoder, initialize_linear
from dexmani_policy.model.vision.point_sampling import subsample_points
from dexmani_policy.model.vision.pointnet import DensePointNet
from dexmani_policy.policy.base_policy import BasePolicy


class ManiFlowEncoder(nn.Module):
    """Condition each point on its frame state, preserving [B, T*N, D] tokens."""

    def __init__(
        self, pc_dim: int, state_dim: int, num_points: int, n_obs_steps: int,
        state_out_dim: int, pc_out_dim: int,
        fps_random_start: bool, state_key: str,
    ) -> None:
        super().__init__()
        self.pc_encoder = DensePointNet(pc_dim, pc_out_dim)
        self.state_key = state_key
        self.state_encoder = StateEncoder(state_dim, state_out_dim)
        self.num_points = num_points
        self.n_obs_steps = n_obs_steps
        self.fps_random_start = fps_random_start

        self.out_dim = self.pc_encoder.out_dim + self.state_encoder.out_dim

    def forward(self, obs: dict) -> torch.Tensor:
        pc = subsample_points(
            obs["point_cloud"], self.num_points, random_start=self.training and self.fps_random_start,
        )

        point_tokens = self.pc_encoder(pc)
        state = self.state_encoder(obs[self.state_key]).unsqueeze(1)
        features = torch.cat((point_tokens, state.expand(-1, point_tokens.shape[1], -1)), dim=-1)
        return features.unflatten(0, (-1, self.n_obs_steps)).flatten(1, 2)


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


class ConsistencyFlow(FlowDecoder):
    def __init__(
        self, model: nn.Module, num_inference_steps: int, denoise_timesteps: int,
        flow_batch_ratio: float, t_sample_mode_for_flow: str,
        t_sample_mode_for_consistency: str, dt_sample_mode_for_consistency: str,
        target_t_sample_mode: str, action_repeat: int,
    ) -> None:
        super().__init__(model, num_inference_steps, action_repeat)
        if not 0 < flow_batch_ratio < 1:
            raise ValueError("flow_batch_ratio must be between 0 and 1")
        if target_t_sample_mode not in {"relative", "absolute"}:
            raise ValueError("target_t_sample_mode must be either 'relative' or 'absolute'")

        self.flow_batch_ratio = flow_batch_ratio
        self.denoise_timesteps = denoise_timesteps
        self.t_sample_mode_for_flow = t_sample_mode_for_flow
        self.t_sample_mode_for_consistency = t_sample_mode_for_consistency
        self.dt_sample_mode_for_consistency = dt_sample_mode_for_consistency
        self.target_t_sample_mode = target_t_sample_mode

    def inference_conditions(self, timesteps, dt):
        target = torch.full_like(timesteps, dt) if self.target_t_sample_mode == "relative" else timesteps + dt
        return self.model.time_condition(timesteps, target)

    def sample_flow_targets(self, actions: torch.Tensor):
        t = sample_flow_time(actions, self.t_sample_mode_for_flow, num_steps=self.denoise_timesteps)
        target_t = torch.zeros_like(t) if self.target_t_sample_mode == "relative" else t

        x0 = torch.randn_like(actions)
        x_t = interpolate_flow(x0, actions, t)
        return x_t, t, target_t, actions - x0

    def sample_consistency_targets(self, actions, cond, ema_model):
        t = sample_flow_time(actions, self.t_sample_mode_for_consistency, num_steps=self.denoise_timesteps)
        dt = sample_flow_time(actions, self.dt_sample_mode_for_consistency, num_steps=self.denoise_timesteps)
        t_next = torch.clamp(t + dt, max=1.0)

        if self.target_t_sample_mode == "relative":
            target_t = target_t_next = dt
        else:
            target_t_next = t_next + dt
            target_t = t_next

        x0 = torch.randn_like(actions)
        x_t = interpolate_flow(x0, actions, t)
        x_next = interpolate_flow(x0, actions, t_next)

        # Extrapolate the EMA velocity to the endpoint, then match it from the earlier time.
        with torch.no_grad():
            v_ema = ema_model(x=x_next, timestep=t_next, target_t=target_t_next, context=cond)
        x1_ema = x_next + v_ema * (1.0 - t_next[:, None, None])
        v_target = (x1_ema - x_t) / (1.0 - t[:, None, None]).clamp_min(1e-6)
        return x_t, t, target_t, v_target

    def compute_loss(
        self, cond: torch.Tensor, actions: torch.Tensor, *,
        ema_decoder: "ConsistencyFlow",
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch_size = actions.shape[0]

        if batch_size < 2:
            raise ValueError("ManiFlow needs at least two samples per microbatch to form both training groups")

        # Split observations before repeating actions. Each DiT-X sees one KV bank per observation.
        flow_count = max(1, min(batch_size - 1, int(batch_size * self.flow_batch_ratio)))
        actions = self.repeat_actions(cond, actions)
        flow_batch_size = flow_count * self.action_repeat

        x_flow, t_flow, target_t_flow, v_flow = self.sample_flow_targets(actions[:flow_batch_size])
        x_cons, t_cons, target_t_cons, v_cons = self.sample_consistency_targets(
            actions[flow_batch_size:], cond[flow_count:], ema_decoder.model,
        )
        pred = self.model(
            x=torch.cat((x_flow, x_cons)),
            timestep=torch.cat((t_flow, t_cons)),
            target_t=torch.cat((target_t_flow, target_t_cons)),
            context=cond,
        )
        loss_flow = F.mse_loss(pred[:flow_batch_size].float(), v_flow.float())
        loss_consistency = F.mse_loss(pred[flow_batch_size:].float(), v_cons.float())

        # Average the two groups separately, regardless of the sampling ratio.
        return loss_flow + loss_consistency, {"loss_flow": loss_flow, "loss_consistency": loss_consistency}


class ManiFlowPolicy(BasePolicy):
    supported_action_keys = ("action", "action_ee", "action_rotvec")
    supports_rtc = True
    requires_ema_for_loss = True  # ConsistencyFlow uses the EMA decoder as its teacher.

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        obs_encoder = ManiFlowEncoder(n_obs_steps=n_obs_steps, **encoder)
        model = ConsistencyDiTX(
            horizon=horizon, action_dim=action_dim, n_obs_steps=n_obs_steps, obs_token_dim=obs_encoder.out_dim,
            **backbone,
        )
        action_decoder = ConsistencyFlow(model, **decoder)
        super().__init__(obs_encoder, action_decoder, horizon, n_obs_steps, center_rotvec=center_rotvec)

    def compute_loss(self, batch: dict, *, ema_model=None):
        return self.action_decoder.compute_loss(
            self.encode_obs(batch["obs"]), self.encode_actions(batch["action"]),
            ema_decoder=ema_model.action_decoder,
        )
