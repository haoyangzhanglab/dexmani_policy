"""Build the configured dataset, bind its training split, and start or resume optimization."""

from typing import TYPE_CHECKING

from hydra.utils import get_class, get_method

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.common.validation import positive_int

if TYPE_CHECKING:
    from dexmani_policy.evaluation.runners.base import EpisodeRunner
    from dexmani_policy.policies.base import BasePolicy


def build_dataset(cfg, *, validation=False):
    """Build training windows or recover the held-out split of a saved run."""
    options = dict(cfg["dataset"])
    dataset_class = get_class(options.pop("_target_"))
    policy_cfg = cfg["policy"]
    policy_class: type[BasePolicy] = get_class(policy_cfg["_target_"])
    runner_class: type[EpisodeRunner] = get_class(cfg["env_runner"]["_target_"])
    action_key = cfg["action_key"]
    for component in (policy_class, runner_class):
        if action_key not in component.supported_action_keys:
            raise ValueError(f"{component.__name__} does not support {action_key=}")
    encoder = policy_cfg["encoder"]
    modalities = policy_class.observation_fields(options.pop("sensor_modalities"), encoder)
    if "num_queries" in policy_cfg:
        options["num_queries"] = policy_cfg["num_queries"]
    dataset = dataset_class(
        zarr_path=cfg["zarr_path"], action_key=action_key, horizon=cfg["horizon"],
        n_obs_steps=cfg["n_obs_steps"], n_action_steps=cfg["n_action_steps"],
        sensor_modalities=modalities, mask_action_padding=policy_class.mask_action_padding,
        pc_dim=encoder.get("pc_dim"), rgb_config=encoder.get("rgb"), **options,
    )
    if validation:
        bind_training_data(cfg, dataset, verify=True, validation=True)
        return dataset.get_validation_dataset()
    return dataset


def bind_training_data(cfg, dataset, *, verify, validation=False):
    """Record a new split or verify it before resuming or reading held-out windows."""
    from dexmani_policy.datasets.loader import WINDOW_SHUFFLE

    store = dataset.episode_store
    store.validate_task(cfg["task_name"])
    metadata = dataset.training_metadata(validation=validation)
    if cfg["dataloader"]["shuffle"]:
        metadata["window_shuffle"] = WINDOW_SHUFFLE
    if verify:
        # Optional fields must also match when a split or shuffling is removed.
        for key in metadata.keys() | {"validation_episodes", "window_shuffle"}:
            if key == "control_dt_s":
                validate_control_dt(metadata[key], cfg[key])
            elif cfg.get(key, ...) != metadata.get(key, ...):
                raise ValueError(f"Dataset or sampling differs from the checkpoint: {key}")
    else:
        cfg.update(metadata)
        if dataset.action_key is not None:
            cfg["dataset"]["sensor_modalities"] = dataset.sensor_modalities
            cfg["normalization"] = {key: cfg["normalization"][key] for key in dataset.shape_meta}


def prepare_training(cfg, dataset, *, resume):
    """Bind the actual demonstration split and convert epoch budgets to optimizer steps."""
    from dexmani_policy.datasets.loader import WindowDataLoader

    bind_training_data(cfg, dataset, verify=resume)
    cfg["zarr_path"] = dataset.episode_store.path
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
