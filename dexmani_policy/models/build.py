"""Construct policies and temporal VAEs from resolved recipes and checkpoint weights."""

from hydra.utils import instantiate

from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.models.action.sequence import ActionModel


def build_policy(cfg, *, state_dict: dict | None = None) -> ActionModel:
    """Build the same policy and affine buffers for training, resume and deployment."""
    horizon, n_obs_steps = cfg["horizon"], cfg["n_obs_steps"]
    if n_obs_steps < 1 or not 1 <= cfg["n_action_steps"] <= horizon - n_obs_steps + 1:
        raise ValueError("Observation history and executed actions must fit in the horizon")
    # Use the recorded frame shapes for both fresh training and checkpoint loading.
    shapes = cfg["shape_meta"]
    policy_cfg = dict(cfg["policy"], action_dim=shapes["action"][-1])
    encoder = policy_cfg["encoder"]
    if encoder.get("state_key") in shapes:
        policy_cfg["encoder"] = dict(encoder, state_dim=shapes[encoder["state_key"]][-1])
    if policy_cfg.get("center_rotvec") and (
        cfg["action_key"] != "action_rotvec" or policy_cfg["action_dim"] not in (22, 44)
    ):
        raise ValueError("policy.center_rotvec requires a 22- or 44-component action_rotvec")
    modes = cfg["normalization"]
    if policy_cfg.get("decoder", {}).get("clip_sample") and modes["action"] != "limits":
        raise ValueError("Action clipping requires normalization.action=limits")
    policy = instantiate(policy_cfg, horizon=horizon, n_obs_steps=n_obs_steps, _convert_="all")
    policy.normalizer = LinearNormalizer(shapes, modes, required_identity_fields=policy.required_identity_fields)
    if state_dict is not None:
        # Assign before creating the optimizer, while the checkpoint is still on CPU.
        policy.load_state_dict(state_dict, assign=True)
        policy.normalizer.validate()
    return policy
