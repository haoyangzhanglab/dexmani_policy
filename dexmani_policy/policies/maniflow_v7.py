"""ManiFlow with frozen multi-level DINOv3 features and a per-frame state token."""

from collections.abc import Sequence
from itertools import pairwise

import torch
from torch import nn

from dexmani_policy.common.validation import positive_float, positive_int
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
        self.n_obs_steps = positive_int(n_obs_steps, "n_obs_steps")
        self.state_key = state_key
        self.state_dim = state_dim
        if vision_batch_size is not None:
            positive_int(vision_batch_size, "vision_batch_size")
        self.vision_batch_size = vision_batch_size

        self.out_dim = positive_int(resampler["hidden_dim"], "resampler.hidden_dim")
        if fusion["output_dim"] != self.out_dim or state_out_dim != self.out_dim:
            raise ValueError(
                f"fusion.output_dim={fusion['output_dim']} and state_out_dim={state_out_dim} "
                f"must match resampler.hidden_dim={self.out_dim}"
            )
        positive_int(resampler["num_queries"], "resampler.num_queries")
        positive_int(resampler["num_layers"], "resampler.num_layers")
        heads = positive_int(resampler["num_heads"], "resampler.num_heads")
        if self.out_dim % heads:
            raise ValueError(f"resampler.hidden_dim={self.out_dim} must be divisible by resampler.num_heads={heads}")
        positive_float(resampler["mlp_ratio"], "resampler.mlp_ratio")
        if not 0 <= resampler["dropout"] < 1:
            raise ValueError(f"resampler.dropout must be in [0, 1), got {resampler['dropout']}")

        if rgb.get("out_dim") is not None:
            positive_int(rgb["out_dim"], "rgb.out_dim")
        self.rgb_encoder = build_rgb_encoder(**rgb)
        # forward_intermediates returns raw block outputs without ViTEncoder.proj.
        backbone = self.rgb_encoder.backbone
        if not (self.rgb_encoder.out_dim == backbone.num_features == fusion["feature_dim"] == 384):
            raise ValueError(
                "ManiFlow v7 requires native DINOv3 intermediate features of width 384, "
                f"got rgb.out_dim={self.rgb_encoder.out_dim}, backbone.num_features={backbone.num_features}, "
                f"fusion.feature_dim={fusion['feature_dim']}"
            )
        indices = fusion["layer_indices"]
        depth = len(backbone.blocks)
        if not isinstance(indices, Sequence) or not indices:
            raise ValueError("fusion.layer_indices must be a nonempty sequence")
        if any(type(i) is not int or not 0 <= i < depth for i in indices):
            raise ValueError(f"fusion.layer_indices must be integer block indices in [0, {depth}), got {indices}")
        if any(a >= b for a, b in pairwise(indices)):
            raise ValueError(f"fusion.layer_indices must be strictly increasing without duplicates, got {indices}")

        self.fusion = MultiLayerFusion(**fusion)
        self.resampler = QueryResampler(**resampler)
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
        state = obs[self.state_key]
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError(f"rgb requires [BT, 3, H, W], got {tuple(rgb.shape)}")
        if state.ndim != 2 or state.shape[1] != self.state_dim:
            raise ValueError(f"{self.state_key} requires [BT, {self.state_dim}], got {tuple(state.shape)}")
        if rgb.shape[0] != state.shape[0]:
            raise ValueError(f"rgb and {self.state_key} must have the same BT, got {rgb.shape[0]} and {state.shape[0]}")
        if rgb.shape[0] % self.n_obs_steps:
            raise ValueError(f"rgb BT={rgb.shape[0]} must be divisible by n_obs_steps={self.n_obs_steps}")
        height, width = rgb.shape[-2:]
        patch_h, patch_w = self.rgb_encoder.backbone.patch_embed.patch_size
        if height % patch_h or width % patch_w:
            raise ValueError(f"rgb size {(height, width)} must be divisible by patch size {(patch_h, patch_w)}")
        if (height, width) != self.rgb_encoder.image_size:
            raise ValueError(f"rgb requires image_size={self.rgb_encoder.image_size}, got {(height, width)}")

        if self.vision_batch_size is not None and rgb.shape[0] > self.vision_batch_size:
            visual = torch.cat([self.encode_images(chunk) for chunk in rgb.split(self.vision_batch_size)])
        else:
            visual = self.encode_images(rgb)
        visual = self.visual_norm(visual)
        state = self.state_norm(self.state_encoder(state)).unsqueeze(1)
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
