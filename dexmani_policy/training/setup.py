"""Build the configured dataset, bind its training split, and start or resume optimization."""

from hydra.utils import get_class, get_method, instantiate

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.common.validation import positive_int


def build_dataset(cfg):
    """Align demonstration windows with the policy and simulator action layout."""
    policy_cfg = cfg["policy"]
    policy_class = get_class(policy_cfg["_target_"])
    runner_class = get_class(cfg["env_runner"]["_target_"])
    action_key = cfg["action_key"]
    for component in (policy_class, runner_class):
        if action_key not in component.supported_action_keys:
            raise ValueError(f"{component.__name__} does not support {action_key=}")
    encoder = policy_cfg["encoder"]
    return instantiate(
        cfg["dataset"], _convert_="all",
        zarr_path=cfg["zarr_path"], action_key=action_key, horizon=cfg["horizon"],
        n_obs_steps=cfg["n_obs_steps"], n_action_steps=cfg["n_action_steps"],
        mask_action_padding=policy_class.mask_action_padding,
        pc_dim=encoder.get("pc_dim"), rgb_config=encoder.get("rgb"),
    )


def prepare_training(cfg, dataset, *, resume):
    """Bind the demonstration split and convert epoch budgets to optimizer steps."""
    from dexmani_policy.datasets.loader import WindowDataLoader

    store = dataset.episode_store
    store.validate_task(cfg["task_name"])
    cfg["zarr_path"] = store.path
    metadata = dataset.training_metadata()
    if resume:
        for key in metadata.keys() | {"validation_episodes"}:
            if key == "control_dt_s":
                validate_control_dt(metadata[key], cfg[key])
            elif cfg.get(key) != metadata.get(key):
                raise ValueError(f"Dataset or sampling differs from the checkpoint: {key}")
    else:
        cfg.update(metadata)
        cfg["normalization"] = {key: cfg["normalization"][key] for key in dataset.shape_meta}

    training = cfg["training"]
    loader = WindowDataLoader(
        dataset, seed=training["seed"], accumulation=training["gradient_accumulation_steps"], **cfg["dataloader"],
    )
    total_steps = training["total_steps"]
    if total_steps is None:
        total_steps = training["num_epochs"] * loader.updates_per_epoch
    training["total_steps"] = positive_int(total_steps, "total_steps")
    return loader


def train_policy(cfg, *, checkpoint=None):
    """Train a policy or a temporal VAE on aligned demonstration windows."""
    from dexmani_policy.models.build import build_policy
    from dexmani_policy.training.optimization import build_optimizer
    from dexmani_policy.training.trainer import Trainer, training_precision

    dataset = build_dataset(cfg)
    loader = prepare_training(cfg, dataset, resume=checkpoint is not None)

    training = cfg["training"]
    with training_precision(training):
        if checkpoint is None:
            initialize = get_method(cfg["initialization"]["_target_"])
            policy = initialize(cfg, dataset)
        else:
            policy = build_policy(cfg, state_dict=checkpoint["model_state"]).to(training["device"])

        if policy.requires_ema_for_loss and not training["use_ema"]:
            raise ValueError(f"{type(policy).__name__} requires training.use_ema=true")
        policy.train()
        optimizer = build_optimizer(policy, **cfg["optimizer"])
        Trainer(cfg, policy, optimizer, checkpoint=checkpoint).train(loader)
