from __future__ import annotations

from typing import Literal

from dexmani_policy.agents.action_decoders.ditx_flow import build_ditx_flow
from dexmani_policy.agents.obs_encoder.rgb_point import RGBPointObservationEncoder
from dexmani_policy.agents.policies.base import Policy


class FlowMatch(Policy):
    required_identity_fields = frozenset({"point_cloud", "camera_intrinsic", "camera_extrinsic"})
    supports_rtc = True
    supported_action_keys = ("action", "action_rotvec")

    def __init__(
        self,
        horizon: int,
        n_obs_steps: int,
        n_action_steps: int,
        action_dim: int,
        pc_dim: int,
        state_dim: int,
        num_points: int,
        pc_encoder_config: dict | None,
        fps_random_config: dict | None,
        rgb_backbone_config: dict | None,
        rgb_backbone_name: Literal["dino", "dinov3", "siglip"],
        n_layers: int,
        hidden_dim: int,
        n_head: int,
        mlp_ratio: float,
        p_drop_attn: float,
        timestep_embed_dim: int,
        num_inference_steps: int,
        qkv_bias: bool,
        qk_norm: bool,
        time_sample_mode: str,
        time_shift_alpha: float,
        factorized: bool,
        action_repeat: int,
        state_key: str,
        center_rotvec: bool = False,
    ) -> None:
        if (state_key == "joint_state" or factorized) and action_dim != 19:
            raise ValueError("Joint-state and factorized FlowMatch require the 7+12 joint action layout")

        obs_encoder = RGBPointObservationEncoder(
            pc_dim=pc_dim,
            state_dim=state_dim,
            state_key=state_key,
            num_points=num_points,
            n_obs_steps=n_obs_steps,
            pc_encoder_config=pc_encoder_config,
            fps_random_config=fps_random_config,
            rgb_backbone_config=rgb_backbone_config,
            rgb_backbone_name=rgb_backbone_name,
        )

        action_decoder = build_ditx_flow(
            horizon=horizon, action_dim=action_dim, n_obs_steps=n_obs_steps, obs_token_dim=obs_encoder.out_dim,
            hidden_dim=hidden_dim, n_layers=n_layers, n_head=n_head, mlp_ratio=mlp_ratio,
            p_drop_attn=p_drop_attn, timestep_embed_dim=timestep_embed_dim, qkv_bias=qkv_bias, qk_norm=qk_norm,
            factorized=factorized, num_inference_steps=num_inference_steps, action_repeat=action_repeat,
            time_sample_mode=time_sample_mode, time_shift_alpha=time_shift_alpha,
        )
        super().__init__(
            obs_encoder=obs_encoder,
            action_decoder=action_decoder,
            horizon=horizon,
            n_obs_steps=n_obs_steps,
            n_action_steps=n_action_steps,
            action_dim=action_dim,
            center_rotvec=center_rotvec,
        )
