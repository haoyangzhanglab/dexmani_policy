"""Initialize the policy, optimizer and optional EMA teacher for a new or resumed run."""

from collections.abc import Callable
from typing import Any, ClassVar, Protocol

from hydra.utils import get_class, get_method
from torch import nn

from dexmani_policy.policies.build import build_policy
from dexmani_policy.training.data import bind_training_data, training_dataset
from dexmani_policy.training.optimization import EMA, build_optimizer
from dexmani_policy.training.trainer import train_steps, training_precision


class TrainingRequirements(Protocol):
    """Training choices needed before a policy or action VAE can be constructed."""

    supported_action_keys: ClassVar[tuple[str, ...]]
    mask_action_padding: ClassVar[bool]
    teacher_inputs: Callable[[], dict[str, nn.Module]] | None


def train_policy(cfg: dict[str, Any], *, checkpoint: dict[str, Any] | None = None) -> None:
    """Train a policy or a temporal VAE on aligned demonstration windows."""
    policy_class: type[TrainingRequirements] = get_class(cfg["policy"]["_target_"])
    ema_cfg = cfg.get("ema")
    if policy_class.teacher_inputs is not None and ema_cfg is None:
        raise ValueError(f"{policy_class.__name__} requires an EMA teacher")
    action_key = cfg["action_key"]
    if action_key not in policy_class.supported_action_keys:
        raise ValueError(f"{policy_class.__name__} does not support {action_key=}")

    dataset = training_dataset(cfg, mask_action_padding=policy_class.mask_action_padding)
    bind_training_data(cfg, dataset, resume=checkpoint is not None)

    training = cfg["training"]
    with training_precision(training):
        if checkpoint is None:
            initialize = get_method(cfg["initialization"]["_target_"])
            policy = initialize(cfg, dataset)
        else:
            policy = build_policy(cfg, state_dict=checkpoint["model_state"]).to(training["device"])

        policy.train()
        optimizer = build_optimizer(policy, **cfg["optimizer"])
        # Copy the uncompiled model once, after freezing any inactive parameters.
        ema = EMA(policy, ema_cfg) if ema_cfg is not None else None
        mode = training.get("compile_mode")
        if mode:
            policy.compile_backbone(mode=mode)
        loss_inputs = {}
        if ema is not None and ema.model.teacher_inputs is not None:
            if mode:
                ema.model.compile_backbone(mode=mode)
            loss_inputs = ema.model.teacher_inputs()
        train_steps(cfg, dataset, policy, optimizer, checkpoint=checkpoint, ema=ema, **loss_inputs)
