"""3D Flow Diffusion Policy. Predict scene motion first, then condition action diffusion on it."""

import torch
from torch import nn
from torch.nn import functional as F

from dexmani_policy.common.validation import positive_float
from dexmani_policy.models.action.backbones.unet1d import ConditionalUnet1D
from dexmani_policy.models.action.denoising.diffusion import DiffusionProcess
from dexmani_policy.models.layers import build_mlp
from dexmani_policy.models.obs.fusion.point_state import PointStateObsEncoder
from dexmani_policy.models.obs.pointcloud.sampling import sample_farthest_points
from dexmani_policy.policies.base import DenoisingPolicy


def query_trajectories(flow):
    """Unpack [B, T, 3M] into [B*M, T, 3] in the same order as the query features."""
    return flow.unflatten(-1, (-1, 3)).transpose(1, 2).flatten(0, 1)


class SceneFlowEncoder(PointStateObsEncoder):
    """Share PointNet between the observation history and the initial FPS anchors."""

    def __init__(self, query_dim, **encoder):
        super().__init__(**encoder)
        if self.pc_dim != 3 or encoder["encoder_type"] != "dp3":
            raise ValueError("3D FDP uses the XYZ PointNet from DP3")
        self.query_mlp = build_mlp([self.pc_encoder.out_dim, query_dim, query_dim], activate_last=True)
        self.flow_projection = nn.Sequential(
            nn.Linear(self.out_dim + query_dim, query_dim), nn.LayerNorm(query_dim),
        )

    def encode_queries(self, obs: dict, queries: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scene = self(obs)
        local = self.pc_encoder.output_projection(self.pc_encoder.mlp(queries))
        features = torch.cat((scene[:, None].expand(-1, queries.size(1), -1), self.query_mlp(local)), dim=-1)
        return scene, self.flow_projection(features), queries


class QueryFlowUnet(ConditionalUnet1D):
    """Denoise [B, T, 3M] as B*M query trajectories with a shared diffusion time per scene."""

    def __init__(self, horizon, num_queries, **backbone):
        super().__init__(horizon=horizon, input_dim=3, **backbone)
        self.action_shape = (horizon, 3 * num_queries)
        nn.init.normal_(self.final_conv[-1].weight, std=0.005)
        nn.init.zeros_(self.final_conv[-1].bias)

    def forward(self, x, timestep, context):
        batch, count, _ = context.shape
        if timestep.numel() > 1:
            timestep = timestep.repeat_interleave(count)
        prediction = super().forward(query_trajectories(x), timestep, context.flatten(0, 1))
        return prediction.unflatten(0, (batch, count)).transpose(1, 2).flatten(2)


class FlowGuidedDecoder(DiffusionProcess):
    """Two independent temporal U-Nets, each denoising a full sequence."""

    def __init__(self, horizon, action_dim, obs_dim, num_queries, plan_dim, backbone, flow_backbone, decoder):
        if decoder["prediction_type"] != "sample" or decoder["action_repeat"] != 1:
            raise ValueError("3D FDP trains one paired clean flow and action prediction per window")
        super().__init__(ConditionalUnet1D(
            horizon=horizon, input_dim=action_dim, context_dim=obs_dim + plan_dim, **backbone,
        ), **decoder)
        self.flow = DiffusionProcess(QueryFlowUnet(horizon, num_queries, **flow_backbone), **decoder)
        self.plan_encoder = nn.Sequential(nn.Conv1d(6, plan_dim, 3, padding=1, bias=False), nn.Mish())
        self.query_gate = nn.Linear(3, plan_dim)

    def action_condition(self, scene, queries, flow):
        delta = query_trajectories(flow)
        path = torch.cat((delta, delta.cumsum(dim=1)), dim=-1)
        motion = self.plan_encoder(path.transpose(1, 2)).mean(dim=-1)
        # Bind motion to its anchor before averaging over the unordered FPS set.
        weights = 1 + self.query_gate(queries).tanh()
        plan = (motion.reshape_as(weights) * weights).mean(dim=1)
        return torch.cat((scene, plan), dim=-1)

    def forward(self, cond, actions, flow, valid):
        scene, flow_cond, queries = cond
        flow_pred, _ = self.flow.training_prediction(flow_cond, flow.flatten(2))
        error = (flow_pred.float().view_as(flow) - flow).abs().mean(dim=-1)
        # Give each window equal weight regardless of visibility or gradient accumulation.
        flow_loss = ((error * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)).mean()

        # Future visibility gates gradients only. Generate the plan from independent noise.
        sampled = self.flow.conditional_sample(flow_cond, grad_last_step=torch.is_grad_enabled()).view_as(flow)
        if sampled.requires_grad:
            sampled = torch.where(valid[..., None], sampled, sampled.detach())
        action_cond = self.action_condition(scene, queries, sampled.flatten(2))
        action_pred, _ = self.training_prediction(action_cond, actions)
        action_loss = F.l1_loss(action_pred.float(), actions)
        return flow_loss + action_loss, {"flow_loss": flow_loss, "action_loss": action_loss}

    @torch.no_grad()
    def conditional_sample(self, cond, *, noise=None, generator=None, rtc=None):
        scene, flow_cond, queries = cond
        flow_noise = action_noise = None
        if noise is not None:
            widths = self.flow.model.action_shape[1], self.model.action_shape[1]
            flow_noise, action_noise = noise.split(widths, dim=-1)
        flow = self.flow.conditional_sample(flow_cond, noise=flow_noise, generator=generator)
        action_cond = self.action_condition(scene, queries, flow)
        return super().conditional_sample(action_cond, noise=action_noise, generator=generator, rtc=rtc)


class FDP3Policy(DenoisingPolicy):
    obs_encoder: SceneFlowEncoder
    action_decoder: FlowGuidedDecoder
    supported_action_keys = ("action", "action_ee", "action_rotvec")
    supports_rtc = True

    def __init__(
        self, horizon, n_obs_steps, action_dim, encoder, backbone, decoder,
        num_queries, flow_scale, plan_dim, flow_backbone, center_rotvec=False,
    ):
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        self.num_queries = num_queries
        self.flow_scale = positive_float(flow_scale, "flow_scale")
        self.obs_encoder = SceneFlowEncoder(flow_backbone["context_dim"], n_obs_steps=n_obs_steps, **encoder)
        self.action_decoder = FlowGuidedDecoder(
            horizon, action_dim, self.obs_encoder.out_dim, num_queries, plan_dim, backbone, flow_backbone, decoder,
        )

    @property
    def noise_shape(self):
        horizon, action_dim = self.action_backbone.action_shape
        return horizon, 3 * self.num_queries + action_dim

    def compile_backbone(self, **kwargs):
        super().compile_backbone(**kwargs)
        self.action_decoder.flow.model.compile(**kwargs)

    def episode_context(self, obs):
        points = obs["point_cloud"][:, 0, :, :3]
        return {"query_points": sample_farthest_points(points, self.num_queries, random_start=False)}

    def encode_obs(self, obs_dict: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs = obs_dict.copy()
        queries = obs.pop("query_points")
        if queries.shape[1:] != (self.num_queries, 3):
            raise ValueError(f"Expected query_points with shape [B, {self.num_queries}, 3]")
        if "point_cloud" in self.normalizer:
            queries = self.normalizer["point_cloud"].normalize(queries)
        return self.obs_encoder.encode_queries(self.preprocess_obs(obs), queries)

    def forward(self, batch: dict, **loss_inputs) -> tuple[torch.Tensor, dict]:
        flow = batch["scene_flow"] / self.flow_scale
        # At depth discontinuities even a visible pixel can jump to a distant surface.
        valid = batch["flow_valid"] & (flow.square().sum(dim=-1) <= 1)
        flow = flow.masked_fill(~valid[..., None], 0)
        return super().forward(batch, flow=flow, valid=valid, **loss_inputs)
