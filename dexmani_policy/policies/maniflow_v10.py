"""ManiFlow V10 with V9 geometry and current-state FiLM in the action backbone."""

import torch
from torch import nn

from dexmani_policy.models.action.backbones.ditx_state_film import StateFiLMConsistencyDiTX
from dexmani_policy.models.action.denoising.consistency_flow_state_film import StateFiLMConsistencyFlow
from dexmani_policy.models.action.denoising.rtc import RTCGuidance
from dexmani_policy.models.obs.pointcloud.mean_max_patch import MeanMaxPointPatchTokenizer
from dexmani_policy.models.obs.pointcloud.transformer import SpatialTransformer
from dexmani_policy.policies.base import DenoisingPolicy


class ManiFlowV10ObsEncoder(nn.Module):
    """Preserve all spatial channels and return the last normalized state separately."""

    def __init__(
        self, pc_dim: int, state_dim: int, n_obs_steps: int, *,
        patch: dict, spatial: dict, state_key: str,
    ) -> None:
        super().__init__()
        if n_obs_steps != 2:
            raise ValueError("ManiFlow V10 requires n_obs_steps=2")
        if pc_dim != 3:
            raise ValueError("ManiFlow V10 requires XYZ (pc_dim=3)")
        if patch["hidden_dim"] != patch["token_dim"]:
            raise ValueError("V10 requires patch.token_dim == patch.hidden_dim to preserve the pooled geometry width")
        self.n_obs_steps = n_obs_steps
        self.state_key = state_key
        self.state_dim = state_dim
        self.patch_encoder = MeanMaxPointPatchTokenizer(input_channels=pc_dim, **patch)
        self.spatial_encoder = SpatialTransformer(channels=self.patch_encoder.out_dim, **spatial)
        self.out_dim = self.spatial_encoder.out_dim

    def forward(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        points, state = obs["point_cloud"], obs[self.state_key]
        if points.ndim != 3 or points.shape[0] % self.n_obs_steps:
            raise ValueError(f"Expected two XYZ frames per sample [B*2, N, 3], got {tuple(points.shape)}")
        if state.shape != (points.shape[0], self.state_dim):
            raise ValueError(f"Expected {self.state_key} of shape [B*2, {self.state_dim}], got {tuple(state.shape)}")
        patches, centers = self.patch_encoder(points)
        geometry = self.spatial_encoder(patches, centers)
        geometry = geometry.unflatten(0, (-1, self.n_obs_steps)).flatten(1, 2)
        current_state = state.unflatten(0, (-1, self.n_obs_steps))[:, -1, :]
        return geometry, current_state


class ManiFlowV10Policy(DenoisingPolicy):
    supported_action_keys = ("action", "action_ee", "action_rotvec")
    supports_rtc = True
    requires_ema_for_loss = True

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        if backbone["state_input_dim"] is None:
            backbone = dict(backbone, state_input_dim=encoder["state_dim"])
        elif encoder["state_dim"] != backbone["state_input_dim"]:
            raise ValueError(
                f"{encoder['state_key']} has {encoder['state_dim']} channels, "
                f"expected state_input_dim={backbone['state_input_dim']}"
            )
        self.obs_encoder = ManiFlowV10ObsEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_backbone = StateFiLMConsistencyDiTX(
            horizon=horizon, action_dim=action_dim, n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim, **backbone,
        )
        self.action_decoder = StateFiLMConsistencyFlow(action_backbone, **decoder)

    def forward(self, batch: dict, **loss_inputs) -> tuple[torch.Tensor, dict]:
        geometry, state = self.encode_obs(batch["obs"])
        targets = self.encode_actions(batch["action"])
        return self.action_decoder(geometry, targets, state_condition=state, **loss_inputs)

    def predict_action(
        self, obs_dict: dict, *, generator: torch.Generator | None = None, noise: torch.Tensor | None = None,
        rtc_prefix: torch.Tensor | None = None, delay_steps: int = 0, rtc_guidance_cap: float = 0.0,
    ) -> torch.Tensor:
        batch_size = next(iter(obs_dict.values())).shape[0]
        prefix = self.prepare_rtc_prefix(rtc_prefix, delay_steps, rtc_guidance_cap, batch_size)
        inference = torch.is_inference_mode_enabled() and prefix is None and self.compile_mode is None
        with torch.inference_mode(inference), torch.no_grad():
            rtc = None
            if prefix is not None:
                rtc = RTCGuidance(self.encode_actions(prefix), self.action_start_index, delay_steps, rtc_guidance_cap)
            geometry, state = self.encode_obs(obs_dict)
            prediction = self.action_decoder.conditional_sample(
                geometry, state_condition=state, noise=noise, generator=generator, rtc=rtc,
            )
            return self.decode_actions(prediction)[:, self.action_start_index:]
