"""Construct policies and temporal VAEs from resolved recipes and checkpoint weights."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from typing import Any

from torch import Tensor, nn

from dexmani_policy.common.actions import DEXJOCO_ACTION_DIM
from dexmani_policy.common.normalizer import LinearNormalizer


def build_policy(cfg: dict[str, Any], *, state_dict: Mapping[str, Tensor] | None = None) -> nn.Module:
    """Build a CPU model using the training split's observation and action shapes.

    A checkpoint supplies normalization buffers. Fit them on the training split for a new run.
    """
    from hydra.utils import instantiate

    shape_meta = cfg["shape_meta"]
    action_dim = shape_meta["action"][-1]
    policy_cfg = dict(cfg["policy"], horizon=cfg["horizon"], action_dim=action_dim)
    if cfg["dataset"]["sensor_modalities"]:
        policy_cfg["n_obs_steps"] = cfg["n_obs_steps"]

    encoder_cfg = policy_cfg.get("encoder", {})
    state_fields: tuple[str, ...] = ()
    if "state_key" in encoder_cfg:
        # Match the state MLP's input order even if the dataset lists sensors differently.
        tactile_fields = ("finger_tactile_force", "taxel_tactile_force")
        tactile = (field for field in tactile_fields if field in shape_meta)
        state_fields = (encoder_cfg["state_key"], *tactile)
        state_dim = sum(shape_meta[field][-1] for field in state_fields)
        policy_cfg["encoder"] = dict(encoder_cfg, state_dim=state_dim)

    if policy_cfg.get("center_rotvec"):
        valid_dims = (DEXJOCO_ACTION_DIM, 2 * DEXJOCO_ACTION_DIM)
        if cfg["action_key"] != "action_rotvec" or action_dim not in valid_dims:
            raise ValueError("policy.center_rotvec requires a 22- or 44-component action_rotvec")

    normalization = cfg["normalization"]
    if policy_cfg.get("decoder", {}).get("clip_sample") and normalization["action"] != "limits":
        raise ValueError("Action clipping requires normalization.action=limits")

    init_context = nullcontext()
    if state_dict is not None:
        from accelerate import init_empty_weights

        # Nonpersistent buffers such as the diffusion grid must be rebuilt on restore.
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
