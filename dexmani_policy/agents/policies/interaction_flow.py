from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from dexmani_policy.agents.action_decoders.backbones.interaction_ditx import (
    ConditionMode,
    InteractionDiTX,
)
from dexmani_policy.agents.action_decoders.flow import RectifiedFlow
from dexmani_policy.agents.obs_encoder.interaction.hand_object_interaction import (
    HandObjectInteractionEncoder,
)
from dexmani_policy.agents.obs_encoder.proprio import StateEncoder
from dexmani_policy.agents.policies.base import Policy


class InteractionObservationEncoder(nn.Module):
    def __init__(
        self, interaction_encoder: HandObjectInteractionEncoder, state_dim: int, n_obs_steps: int,
        condition_mode: ConditionMode,
    ) -> None:
        super().__init__()
        self.interaction_encoder = interaction_encoder
        self.condition_mode = condition_mode
        self.state_encoder = StateEncoder(state_dim, interaction_encoder.out_dim)
        self.n_obs_steps = n_obs_steps

    @property
    def rgb_encoder(self):
        return self.interaction_encoder.rgb_encoder

    @property
    def effective_config(self) -> dict:
        return self.interaction_encoder.effective_config

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        scene_tokens, scene_points = self.interaction_encoder.encode_scene(obs)
        tokens = []
        if self.condition_mode != "interaction_state":
            tokens.append(scene_tokens.unflatten(0, (-1, self.n_obs_steps)).flatten(1, 2))
        state = self.state_encoder(obs["joint_state"]).unflatten(0, (-1, self.n_obs_steps))
        tokens.append(state)
        if self.condition_mode != "scene_state":
            interaction = self.interaction_encoder.encode_interaction(obs, scene_tokens, scene_points)
            tokens.append(interaction.unflatten(0, (-1, self.n_obs_steps)).flatten(1, 2))
        return torch.cat(tokens, dim=1)


class InteractionRectifiedFlow(RectifiedFlow):
    def _sampling_velocity(self, cond, timesteps):
        if self.training or self.model.training or len(timesteps) == 1:
            return super()._sampling_velocity(cond, timesteps)

        context_kv = self.model.prepare_context_kv(cond)
        modulations = self.model.sampling_modulations(timesteps, self.num_inference_steps)

        def predict_velocity(sample, _index, _timestep):
            tokens = self.model.forward_tokens(
                sample, cond, next(modulations), context_kv=context_kv,
            )
            return self.model.final_layer(tokens)

        return predict_velocity


class InteractionFlow(Policy):
    required_identity_fields = frozenset({
        "point_cloud", "camera_intrinsic", "camera_extrinsic", "eef_pose", "fingertip_xyz",
    })

    def __init__(
        self,
        horizon: int,
        n_obs_steps: int,
        n_action_steps: int,
        action_dim: int,
        pc_dim: int = 3,
        state_dim: int = 19,
        num_points: int = 1024,
        patch_config: dict | None = None,
        spatial_config: dict | None = None,
        fps_random_config: dict | None = None,
        rgb_backbone_name: Literal["dino", "dinov3", "siglip"] = "dino",
        rgb_backbone_config: dict | None = None,
        rgb_semantic_sampling: Literal["center", "group_mean"] = "center",
        n_layers: int = 6,
        hidden_dim: int = 768,
        n_head: int = 8,
        mlp_ratio: float = 4.0,
        p_drop_attn: float = 0.1,
        qkv_bias: bool = False,
        qk_norm: bool = True,
        timestep_embed_dim: int = 128,
        num_inference_steps: int = 10,
        time_sample_mode: str = "beta",
        time_shift_alpha: float = 3.0,
        action_repeat: int = 4,
        condition_mode: ConditionMode = "full",
    ) -> None:
        if condition_mode not in ("full", "scene_state", "interaction_state"):
            raise ValueError(f"Unknown InteractionFlow condition mode: {condition_mode}")
        interaction_encoder = HandObjectInteractionEncoder(
            pc_dim=pc_dim, num_points=num_points, patch_config=patch_config,
            spatial_config=spatial_config, fps_random_config=fps_random_config,
            rgb_backbone_name=rgb_backbone_name, rgb_backbone_config=rgb_backbone_config,
            rgb_semantic_sampling=rgb_semantic_sampling, scene_only=condition_mode == "scene_state",
        )
        obs_encoder = InteractionObservationEncoder(interaction_encoder, state_dim, n_obs_steps, condition_mode)
        backbone = InteractionDiTX(
            horizon=horizon, action_dim=action_dim, n_obs_steps=n_obs_steps,
            obs_token_dim=interaction_encoder.out_dim,
            condition_mode=condition_mode, num_scene_tokens=interaction_encoder.patch_encoder.num_patches,
            n_layers=n_layers, hidden_dim=hidden_dim, n_head=n_head, mlp_ratio=mlp_ratio,
            p_drop_attn=p_drop_attn, qkv_bias=qkv_bias, qk_norm=qk_norm,
            timestep_embed_dim=timestep_embed_dim,
        )
        super().__init__(
            obs_encoder=obs_encoder,
            action_decoder=InteractionRectifiedFlow(
                model=backbone,
                num_inference_steps=num_inference_steps,
                action_repeat=action_repeat,
                time_sample_mode=time_sample_mode,
                time_shift_alpha=time_shift_alpha,
            ),
            horizon=horizon, n_obs_steps=n_obs_steps, n_action_steps=n_action_steps,
            action_dim=action_dim,
        )
