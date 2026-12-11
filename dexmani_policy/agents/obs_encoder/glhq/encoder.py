from collections.abc import Sequence
from typing import Literal

import torch
from torch import nn

from dexmani_policy.agents.obs_encoder.hand_query import (
    GeometryAwareHandQueryObservationEncoder,
)
from dexmani_policy.agents.obs_encoder.proprio import StateEncoder
from dexmani_policy.agents.obs_encoder.rgb.build import build_rgb_encoder

from .resampler import GlobalRGBResampler


class GLHQObservationEncoder(GeometryAwareHandQueryObservationEncoder):
    """Append global RGB and joint-state tokens to each frame's HandQuery tokens."""

    def __init__(
        self,
        n_obs_steps: int,
        rgb_backbone_name: Literal["dino", "dinov3", "siglip"],
        rgb_backbone_config: dict,
        rgb_resampler_config: dict,
        state_key: str,
        state_dim: int,
        state_hidden_dims: Sequence[int],
        **hand_query_config,
    ) -> None:
        super().__init__(n_obs_steps=n_obs_steps, **hand_query_config)
        self.rgb_encoder, self.image_processor = build_rgb_encoder(rgb_backbone_name, rgb_backbone_config)
        self.resampler = GlobalRGBResampler(self.rgb_encoder.out_dim, self.out_dim, **rgb_resampler_config)
        self.state_key = state_key
        self.state_encoder = StateEncoder(state_dim, self.out_dim, state_hidden_dims)
        self.state_norm = nn.LayerNorm(self.out_dim)
        self.type_embeddings = nn.Parameter(torch.empty(2, self.out_dim))
        nn.init.normal_(self.type_embeddings, std=0.02)

    def encode_frame_tokens(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        hand = super().encode_frame_tokens(obs)
        images = self.image_processor.process_images(obs["rgb"])
        rgb = self.resampler(self.rgb_encoder(images, return_patches=True))
        state = self.state_norm(self.state_encoder(obs[self.state_key])).unsqueeze(1)
        rgb = rgb + self.type_embeddings[0].to(rgb.dtype)
        state = state + self.type_embeddings[1].to(state.dtype)
        return torch.cat((hand, rgb, state), dim=1)
