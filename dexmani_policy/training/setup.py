"""Build the configured dataset, bind its training split, and start or resume optimization."""

from typing import Any

from hydra.utils import get_class, get_method

from dexmani_policy.datasets.demonstrations import DemonstrationDataset
from dexmani_policy.models.build import build_policy
from dexmani_policy.policies.base import BasePolicy
from dexmani_policy.training.optimization import build_optimizer
from dexmani_policy.training.trainer import train_steps, training_precision


def train_policy(cfg: dict[str, Any], *, checkpoint: dict[str, Any] | None = None) -> None:
    """Train a policy or a temporal VAE on aligned demonstration windows."""
    policy_class: type[BasePolicy] = get_class(cfg["policy"]["_target_"])
    if policy_class.requires_ema_for_loss and cfg["ema"] is None:
        raise ValueError(f"{policy_class.__name__} requires an EMA teacher")
    action_key = cfg["action_key"]
    if action_key not in policy_class.supported_action_keys:
        raise ValueError(f"{policy_class.__name__} does not support {action_key=}")

    dataset = DemonstrationDataset(cfg, mask_action_padding=policy_class.mask_action_padding)
    dataset.prepare_training(cfg, resume=checkpoint is not None)

    training = cfg["training"]
    with training_precision(training):
        if checkpoint is None:
            initialize = get_method(cfg["initialization"]["_target_"])
            policy = initialize(cfg, dataset)
        else:
            policy = build_policy(cfg, state_dict=checkpoint["model_state"]).to(training["device"])

        policy.train()
        optimizer = build_optimizer(policy, **cfg["optimizer"])
        train_steps(cfg, dataset, policy, optimizer, checkpoint=checkpoint)
