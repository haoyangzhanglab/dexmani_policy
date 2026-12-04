from .backbones.ditx import DiTX
from .backbones.factorized_action_io import FactorizedActionIO
from .flow import RectifiedFlow


def build_ditx_flow(
    *, horizon: int, action_dim: int, n_obs_steps: int, obs_token_dim: int,
    hidden_dim: int, n_layers: int, n_head: int, mlp_ratio: float, p_drop_attn: float,
    timestep_embed_dim: int, qkv_bias: bool, qk_norm: bool, factorized: bool,
    num_inference_steps: int, action_repeat: int, time_sample_mode: str, time_shift_alpha: float,
) -> RectifiedFlow:
    backbone = DiTX(
        horizon=horizon, action_dim=action_dim, n_obs_steps=n_obs_steps, obs_token_dim=obs_token_dim,
        hidden_dim=hidden_dim, n_layers=n_layers, n_head=n_head, mlp_ratio=mlp_ratio,
        p_drop_attn=p_drop_attn, timestep_embed_dim=timestep_embed_dim, qkv_bias=qkv_bias, qk_norm=qk_norm,
        action_io=FactorizedActionIO(horizon, hidden_dim) if factorized else None,
    )
    return RectifiedFlow(
        model=backbone, num_inference_steps=num_inference_steps, action_repeat=action_repeat,
        share_context_kv=True, time_sample_mode=time_sample_mode, time_shift_alpha=time_shift_alpha,
    )
