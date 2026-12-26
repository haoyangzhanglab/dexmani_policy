"""Construct policies and temporal VAEs from resolved recipes and checkpoint weights."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import torch

from dexmani_policy.common.normalizer import LinearNormalizer

if TYPE_CHECKING:
    from dexmani_policy.models.action.denoising.flow import RectifiedFlow


def build_policy(cfg: dict[str, Any], *, state_dict: Mapping[str, torch.Tensor] | None = None) -> torch.nn.Module:
    """Build a policy or temporal VAE in the coordinates of the demonstrations.

    Args:
        cfg: Resolved recipe with observation and physical action shapes from the training split.
        state_dict: Optional CPU checkpoint tensors, including normalization buffers.

    Returns:
        The configured module on CPU. For a new run, fit the normalizer before training.
    """
    from hydra.utils import instantiate

    shapes = cfg["shape_meta"]
    policy_cfg = dict(cfg["policy"], horizon=cfg["horizon"], action_dim=shapes["action"][-1])
    if "encoder" in policy_cfg:
        policy_cfg["n_obs_steps"] = cfg["n_obs_steps"]
        encoder = policy_cfg["encoder"]
        if "state_key" in encoder:
            policy_cfg["encoder"] = dict(encoder, state_dim=shapes[encoder["state_key"]][-1])
    if policy_cfg.get("center_rotvec") and (
        cfg["action_key"] != "action_rotvec" or policy_cfg["action_dim"] not in (22, 44)
    ):
        raise ValueError("policy.center_rotvec requires a 22- or 44-component action_rotvec")
    modes = cfg["normalization"]
    if policy_cfg.get("decoder", {}).get("clip_sample") and modes["action"] != "limits":
        raise ValueError("Action clipping requires normalization.action=limits")
    # Rebuild nonpersistent buffers such as the diffusion grid even on restore.
    context = nullcontext()
    if state_dict is not None:
        from accelerate import init_empty_weights

        context = init_empty_weights(include_buffers=False)
    with context:
        policy = instantiate(policy_cfg, _convert_="all")
    policy.normalizer = LinearNormalizer(shapes, modes)
    if state_dict is not None:
        # Assign before creating the optimizer, while the checkpoint is still on CPU.
        policy.load_state_dict(state_dict, assign=True)
        policy.normalizer.validate()
    return policy


def build_ditx_flow(
    backbone: dict[str, Any],
    decoder: dict[str, Any],
    *,
    horizon: int,
    action_dim: int,
    n_obs_steps: int,
    obs_token_dim: int,
    arm_dim: int | None = None,
) -> RectifiedFlow:
    """Build DiT-X in continuous, hand-rank or segment-latent coordinates."""
    from dexmani_policy.common.actions import arm_hand_dims
    from dexmani_policy.models.action.backbones.ditx import DiTX
    from dexmani_policy.models.action.denoising.flow import RectifiedFlow

    options = backbone.copy()
    if options.pop("factorized", False):
        # A hand rank replaces the whole hand, so DQ-RISE supplies the physical arm width.
        options["arm_dim"] = arm_dim if arm_dim is not None else arm_hand_dims(action_dim)[0]
    model = DiTX(
        horizon=horizon, action_dim=action_dim, n_obs_steps=n_obs_steps, obs_token_dim=obs_token_dim, **options
    )
    return RectifiedFlow(model, **decoder)
