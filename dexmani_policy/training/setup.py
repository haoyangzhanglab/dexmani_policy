"""Initialize the policy, optimizer and optional EMA teacher for a new or resumed run."""

from typing import Any

from hydra.utils import get_class, get_method

from dexmani_policy.datasets.demo import DemoDataset
from dexmani_policy.models.action.base import ActionModel
from dexmani_policy.models.action.denoising.consistency import ConsistencyFlow
from dexmani_policy.policies.build import build_policy
from dexmani_policy.training.ema import EMA
from dexmani_policy.training.optim import build_optimizer
from dexmani_policy.training.trainer import train_precision, train_steps


def train_policy(cfg: dict[str, Any], *, checkpoint: dict[str, Any] | None = None) -> None:
    """Train a policy or a temporal VAE on aligned demonstration windows."""
    training = cfg["training"]
    if checkpoint is not None and checkpoint["global_step"] >= training["total_steps"]:
        print(f"Training already complete at step {checkpoint['global_step']}")
        return

    policy_cls: type[ActionModel] = get_class(cfg["policy"]["_target_"])
    action_key = cfg["action_key"]
    if action_key not in policy_cls.supported_action_keys:
        raise ValueError(f"{policy_cls.__name__} does not support {action_key=}")

    dataset_target = cfg["dataset"].get("_target_")
    if dataset_target:
        dataset = get_class(dataset_target)(cfg)
    else:
        dataset = DemoDataset(cfg, mask_action_padding=policy_cls.mask_action_padding)
    dataset.bind_config(cfg, resume=checkpoint is not None)

    with train_precision(training):
        if checkpoint is None:
            initialize = get_method(cfg["initialization"]["_target_"])
            policy = initialize(cfg, dataset)
        else:
            policy = build_policy(cfg, state_dict=checkpoint["model_state"]).to(training["device"])

        policy.train()
        optimizer = build_optimizer(policy, **cfg["optimizer"])

        # Copy the uncompiled model once, after freezing any inactive parameters.
        ema = EMA(policy, cfg["ema"]) if cfg["ema"] is not None else None

        compile_mode = training["compile_mode"]
        if compile_mode:
            policy.compile_backbone(mode=compile_mode)

        loss_inputs = {}
        if isinstance(policy.action_decoder, ConsistencyFlow):
            if ema is None:
                raise ValueError(f"{policy_cls.__name__} requires an EMA teacher for training")
            if compile_mode:
                ema.model.compile_backbone(mode=compile_mode)

            # The teacher reuses student observations and only predicts the velocity.
            loss_inputs["ema_model"] = ema.model.action_decoder.model

        train_steps(cfg, dataset, policy, optimizer, checkpoint=checkpoint, ema=ema, **loss_inputs)
