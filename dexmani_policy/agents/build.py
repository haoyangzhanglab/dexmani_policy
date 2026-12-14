"""Construct a policy from a Hydra recipe or the resolved recipe in a checkpoint."""

from hydra.utils import instantiate

from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.validation import positive_int


def build_policy(cfg, *, state_dict: dict | None = None) -> Policy:
    """Build the same policy and affine buffers for training, resume and deployment."""
    horizon = positive_int(cfg["horizon"], "horizon")
    n_obs_steps = positive_int(cfg["n_obs_steps"], "n_obs_steps")
    if positive_int(cfg["n_action_steps"], "n_action_steps") > horizon - n_obs_steps + 1:
        raise ValueError("n_action_steps must fit in the horizon starting at n_obs_steps - 1")
    agent = cfg["agent"]
    if agent.get("center_rotvec") and (cfg["action_key"] != "action_rotvec" or agent["action_dim"] not in (22, 44)):
        raise ValueError("agent.center_rotvec requires a 22- or 44-component action_rotvec")
    if agent.get("decoder", {}).get("clip_sample") and cfg["normalization"]["action"] != "limits":
        raise ValueError(
            "DDIM clips actions to [-1, 1]. Use normalization.action=limits or agent.decoder.clip_sample=false"
        )

    policy = instantiate(agent, horizon=horizon, n_obs_steps=n_obs_steps, _convert_="all")
    policy.normalizer = LinearNormalizer(
        cfg["normalization_dims"], cfg["normalization"], required_identity_fields=policy.required_identity_fields,
    )
    if state_dict is not None:
        # Assign before creating the optimizer, while the checkpoint is still on CPU.
        policy.load_state_dict(state_dict, assign=True)
        policy.normalizer.validate()
    return policy
