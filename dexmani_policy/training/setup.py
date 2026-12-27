"""Initialize the policy, optimizer and optional EMA teacher for a new or resumed run."""

from typing import Any

from hydra.utils import get_class, get_method

from dexmani_policy.models.action.base import ActionModel
from dexmani_policy.models.action.denoising.consistency import ConsistencyFlow
from dexmani_policy.policies.build import build_policy
from dexmani_policy.training.data import bind_dataset, build_dataset
from dexmani_policy.training.optim import EMA, build_optimizer
from dexmani_policy.training.trainer import train_precision, train_steps


def train_policy(cfg: dict[str, Any], *, checkpoint: dict[str, Any] | None = None) -> None:
    """Train a policy or a temporal VAE on aligned demonstration windows."""
    policy_cls: type[ActionModel] = get_class(cfg["policy"]["_target_"])
    ema_cfg = cfg["ema"]
    action_key = cfg["action_key"]
    if action_key not in policy_cls.supported_action_keys:
        raise ValueError(f"{policy_cls.__name__} does not support {action_key=}")

    dataset = build_dataset(cfg, mask_action_padding=policy_cls.mask_action_padding)
    bind_dataset(cfg, dataset, resume=checkpoint is not None)

    training = cfg["training"]
    with train_precision(training):
        if checkpoint is None:
            initialize = get_method(cfg["initialization"]["_target_"])
            policy = initialize(cfg, dataset)
        else:
            policy = build_policy(cfg, state_dict=checkpoint["model_state"]).to(training["device"])

        policy.train()
        optimizer = build_optimizer(policy, **cfg["optimizer"])
        # Copy the uncompiled model once, after freezing any inactive parameters.
        ema = EMA(policy, ema_cfg) if ema_cfg is not None else None
        mode = training["compile_mode"]
        if mode:
            policy.compile_backbone(mode=mode)
        loss_inputs = {}
        if isinstance(policy.action_decoder, ConsistencyFlow):
            if ema is None:
                raise ValueError(f"{policy_cls.__name__} requires an EMA teacher for training")
            if mode:
                ema.model.compile_backbone(mode=mode)
            # The teacher reuses student observations and only predicts the velocity.
            loss_inputs["ema_model"] = ema.model.action_decoder.model
        train_steps(cfg, dataset, policy, optimizer, checkpoint=checkpoint, ema=ema, **loss_inputs)
