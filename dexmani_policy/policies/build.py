"""Construct policies and temporal VAEs from resolved recipes and checkpoint weights."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from typing import Any

import torch

from dexmani_policy.common.normalizer import LinearNormalizer


def build_policy(cfg: dict[str, Any], *, state_dict: Mapping[str, torch.Tensor] | None = None) -> torch.nn.Module:
    """Build a policy or temporal VAE in the coordinates of the demonstrations.

    Args:
        cfg: Resolved recipe with observation and physical action shapes from the training split.
        state_dict: Optional CPU checkpoint tensors, including normalization buffers.

    Returns:
        The configured module on CPU. For a new run, fit the normalizer before training.
    """
    from hydra.utils import instantiate

    shape_meta = cfg["shape_meta"]
    policy_cfg = dict(cfg["policy"], horizon=cfg["horizon"], action_dim=shape_meta["action"][-1])
    if cfg["dataset"]["sensor_modalities"]:
        policy_cfg["n_obs_steps"] = cfg["n_obs_steps"]

    encoder_cfg = policy_cfg.get("encoder", {})
    state_fields: tuple[str, ...] = ()
    if "state_key" in encoder_cfg:
        # BasePolicy concatenates these fields in this order before the state projection.
        tactile_fields = ("finger_tactile_force", "taxel_tactile_force")
        state_fields = (encoder_cfg["state_key"], *(field for field in tactile_fields if field in shape_meta))
        state_dim = sum(shape_meta[field][-1] for field in state_fields)
        policy_cfg["encoder"] = dict(encoder_cfg, state_dim=state_dim)

    if policy_cfg.get("center_rotvec") and (
        cfg["action_key"] != "action_rotvec" or policy_cfg["action_dim"] not in (22, 44)
    ):
        raise ValueError("policy.center_rotvec requires a 22- or 44-component action_rotvec")

    normalization = cfg["normalization"]
    if policy_cfg.get("decoder", {}).get("clip_sample") and normalization["action"] != "limits":
        raise ValueError("Action clipping requires normalization.action=limits")

    # Rebuild nonpersistent buffers such as the diffusion grid even on restore.
    init_context = nullcontext()
    if state_dict is not None:
        from accelerate import init_empty_weights

        init_context = init_empty_weights(include_buffers=False)

    with init_context:
        policy = instantiate(policy_cfg, _convert_="all")

    policy.state_fields = state_fields
    policy.normalizer = LinearNormalizer(shape_meta, normalization)

    if state_dict is not None:
        # Assign before creating the optimizer, while the checkpoint is still on CPU.
        policy.load_state_dict(state_dict, assign=True)
        policy.normalizer.validate()
    return policy
