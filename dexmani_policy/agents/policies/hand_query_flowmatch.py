from __future__ import annotations

from collections.abc import Sequence

from dexmani_policy.agents.action_decoders.backbones.ditx import DiTX
from dexmani_policy.agents.action_decoders.backbones.factorized_action_io import (
    FactorizedActionIO,
)
from dexmani_policy.agents.action_decoders.flow import RectifiedFlow
from dexmani_policy.agents.obs_encoder.hand_query import (
    GeometryAwareHandQueryObservationEncoder,
)
from dexmani_policy.agents.policies.base import Policy


class HandQueryFlowMatch(Policy):
    """Flow-matching policy conditioned on geometry-aware, tactile-modulated hand queries."""

    required_identity_fields = frozenset(
        {"point_cloud", "eef_pose", "fingertip_xyz", "finger_tactile_force"}
    )
    supports_rtc = True
    supported_action_keys = ("action",)

    def __init__(
        self,
        horizon: int = 16,
        n_obs_steps: int = 2,
        n_action_steps: int = 8,
        action_dim: int = 19,
        pc_dim: int = 3,
        num_points: int = 1024,
        pc_encoder_config: dict | None = None,
        fps_random_config: dict | None = None,
        hand_position_num_bands: int = 4,
        hand_position_scale: float = 0.10,
        tactile_hidden_dim: int = 64,
        tactile_force_scale: Sequence[float] = (1.0, 1.0, 1.0),
        tactile_residual_scale: float = 0.1,
        geometry_num_heads: int = 8,
        geometry_num_bands: int = 4,
        geometry_scale: float = 0.10,
        geometry_hidden_dim: int = 64,
        n_layers: int = 6,
        hidden_dim: int = 768,
        n_head: int = 8,
        mlp_ratio: float = 4.0,
        p_drop_attn: float = 0.1,
        timestep_embed_dim: int = 128,
        num_inference_steps: int = 10,
        qkv_bias: bool = False,
        qk_norm: bool = True,
        time_sample_mode: str = "beta",
        time_shift_alpha: float = 3.0,
        factorized: bool = False,
        action_repeat: int = 4,
    ) -> None:
        if action_dim != 19:
            raise ValueError("HandQueryFlowMatch requires joint action=7+12")

        obs_encoder = GeometryAwareHandQueryObservationEncoder(
            pc_dim=pc_dim,
            num_points=num_points,
            n_obs_steps=n_obs_steps,
            pc_encoder_config=pc_encoder_config,
            fps_random_config=fps_random_config,
            hand_position_num_bands=hand_position_num_bands,
            hand_position_scale=hand_position_scale,
            tactile_hidden_dim=tactile_hidden_dim,
            tactile_force_scale=tactile_force_scale,
            tactile_residual_scale=tactile_residual_scale,
            geometry_num_heads=geometry_num_heads,
            geometry_num_bands=geometry_num_bands,
            geometry_scale=geometry_scale,
            geometry_hidden_dim=geometry_hidden_dim,
        )

        backbone = DiTX(
            horizon=horizon,
            action_dim=action_dim,
            n_obs_steps=n_obs_steps,
            obs_token_dim=obs_encoder.out_dim,
            timestep_embed_dim=timestep_embed_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            n_head=n_head,
            mlp_ratio=mlp_ratio,
            p_drop_attn=p_drop_attn,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            action_io=FactorizedActionIO(horizon, hidden_dim) if factorized else None,
        )
        action_decoder = RectifiedFlow(
            model=backbone,
            num_inference_steps=num_inference_steps,
            action_repeat=action_repeat,
            share_context_kv=True,
            time_sample_mode=time_sample_mode,
            time_shift_alpha=time_shift_alpha,
        )
        super().__init__(
            obs_encoder=obs_encoder,
            action_decoder=action_decoder,
            horizon=horizon,
            n_obs_steps=n_obs_steps,
            n_action_steps=n_action_steps,
            action_dim=action_dim,
        )
