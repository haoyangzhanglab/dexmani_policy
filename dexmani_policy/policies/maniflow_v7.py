"""ManiFlow with frozen multi-level DINOv3 features and a per-frame state token."""

import torch
from torch import nn

from dexmani_policy.models.action.backbones.ditx import ConsistencyDiTX
from dexmani_policy.models.action.denoising.consistency_flow import ConsistencyFlow
from dexmani_policy.models.layers import WEIGHT_INIT_STD, StateEncoder
from dexmani_policy.models.obs.rgb.base import build_rgb_encoder
from dexmani_policy.models.obs.rgb.resampler import MultiLayerFusion, QueryResampler
from dexmani_policy.policies.base import DenoisingPolicy


class ManiFlowV7ObsEncoder(nn.Module):
    """Keep visual queries and the state token together for each DiT-X frame embedding."""

    def __init__(
        self, state_dim: int, n_obs_steps: int, *, state_key: str, state_out_dim: int,
        rgb: dict, fusion: dict, resampler: dict, token_type_embedding: bool,
        vision_batch_size: int | None = None,
    ) -> None:
        super().__init__()
        if rgb["name"] != "dinov3" or rgb["tune_mode"] != "freeze" or rgb["readout"] != "patches":
            raise ValueError("ManiFlow v7 requires frozen DINOv3 patch features")
        self.n_obs_steps = n_obs_steps
        self.state_key = state_key
        self.vision_batch_size = vision_batch_size
        self.rgb_encoder = build_rgb_encoder(**rgb)
        self.fusion = MultiLayerFusion(**fusion)
        self.resampler = QueryResampler(**resampler)
        self.out_dim = resampler["hidden_dim"]
        self.state_encoder = StateEncoder(state_dim, state_out_dim)
        self.visual_norm = nn.LayerNorm(self.out_dim)
        self.state_norm = nn.LayerNorm(state_out_dim)
        self.token_type_embedding = None
        if token_type_embedding:
            self.token_type_embedding = nn.Parameter(torch.empty(1, 2, self.out_dim))
            nn.init.normal_(self.token_type_embedding, std=WEIGHT_INIT_STD)

    def encode_images(self, rgb: torch.Tensor) -> torch.Tensor:
        """Compress a chunk of frames before concatenating the visual tokens."""
        with torch.no_grad():
            features = self.rgb_encoder.forward_intermediates(rgb, self.fusion.layer_indices)
        return self.resampler(self.fusion(features))

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return [B, T*(Q+1), D] with one state token after each frame's queries."""
        rgb = obs["rgb"]
        if rgb.shape[-2:] != self.rgb_encoder.image_size:
            raise ValueError(f"ManiFlow v7 expects full frames fitted to {self.rgb_encoder.image_size} before encoding")
        if self.vision_batch_size is not None and rgb.shape[0] > self.vision_batch_size:
            visual = torch.cat([self.encode_images(chunk) for chunk in rgb.split(self.vision_batch_size)])
        else:
            visual = self.encode_images(rgb)
        visual = self.visual_norm(visual)
        state = self.state_norm(self.state_encoder(obs[self.state_key])).unsqueeze(1)
        if self.token_type_embedding is not None:
            visual = visual + self.token_type_embedding[:, :1].to(visual.dtype)
            state = state + self.token_type_embedding[:, 1:].to(state.dtype)
        tokens = torch.cat((visual, state), dim=1)
        return tokens.unflatten(0, (-1, self.n_obs_steps)).flatten(1, 2)


class ManiFlowV7Policy(DenoisingPolicy):
    """Condition ManiFlow's two-time velocity field on RGB and proprioception."""

    supported_action_keys = ("action", "action_ee", "action_rotvec")
    supports_rtc = True
    requires_ema_for_loss = True

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        self.obs_encoder = ManiFlowV7ObsEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_backbone = ConsistencyDiTX(
            horizon=horizon, action_dim=action_dim, n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim, **backbone,
        )
        self.action_decoder = ConsistencyFlow(action_backbone, **decoder)
