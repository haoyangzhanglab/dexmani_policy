"""Construct policies and temporal VAEs from resolved recipes and checkpoint weights."""

from contextlib import nullcontext

from hydra.utils import instantiate

from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.policies.base import BasePolicy


def build_policy(cfg, *, state_dict: dict | None = None) -> BasePolicy:
    """Build the same policy and affine buffers for training, resume and deployment."""
    shapes = cfg["shape_meta"]
    policy_cfg = dict(cfg["policy"], action_dim=shapes["action"][-1])
    encoder = policy_cfg["encoder"]
    if not cfg["dataset"]["sensor_modalities"]:
        del policy_cfg["encoder"]
    elif "state_key" in encoder:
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
        policy = instantiate(policy_cfg, horizon=cfg["horizon"], n_obs_steps=cfg["n_obs_steps"], _convert_="all")
    policy.normalizer = LinearNormalizer(shapes, modes)
    if state_dict is not None:
        # Assign before creating the optimizer, while the checkpoint is still on CPU.
        policy.load_state_dict(state_dict, assign=True)
        policy.normalizer.validate()
    return policy
