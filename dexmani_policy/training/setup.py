"""Build the configured dataset, bind its training split, and start or resume optimization."""

from hydra.utils import get_class, get_method, instantiate

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.common.validation import positive_int


def build_dataset(cfg):
    """Build the input windows without opening a simulator or creating a run."""
    options = cfg["dataset"]
    policy_cfg = cfg["policy"]
    policy_class = get_class(policy_cfg["_target_"])
    action_key = cfg["action_key"]
    for component in (policy_class, get_class(cfg["env_runner"]["_target_"])):
        if action_key not in component.supported_action_keys:
            raise ValueError(f"{component.__name__} does not support {action_key=}")
    encoder = policy_cfg["encoder"]
    modalities = policy_class.observation_fields(options["sensor_modalities"], encoder)
    return instantiate(
        options, zarr_path=cfg["zarr_path"], action_key=action_key, horizon=cfg["horizon"],
        n_obs_steps=cfg["n_obs_steps"], n_action_steps=cfg["n_action_steps"],
        sensor_modalities=modalities, mask_action_padding=policy_class.mask_action_padding,
        pc_dim=encoder.get("pc_dim"), _convert_="all",
    )


def prepare_training(cfg, dataset, *, resume):
    """Bind the actual demonstration split and convert epoch budgets to optimizer steps."""
    from dexmani_policy.datasets.loader import WINDOW_SHUFFLE, WindowDataLoader

    store = dataset.episode_store
    store.validate_task(cfg["task_name"])
    cfg["zarr_path"] = store.path
    metadata = dataset.training_metadata()
    if cfg["dataloader"]["shuffle"]:
        metadata["window_shuffle"] = WINDOW_SHUFFLE
    if resume:
        for key, value in metadata.items():
            if key == "control_dt_s":
                validate_control_dt(value, cfg[key])
            elif cfg.get(key, ...) != value:
                raise ValueError(f"Training data or sampling changed on resume: {key}")
    else:
        cfg.update(metadata)
        if dataset.action_key is not None:
            cfg["dataset"]["sensor_modalities"] = dataset.sensor_modalities
            cfg["normalization"] = {key: cfg["normalization"][key] for key in dataset.shape_meta}

    training = cfg["training"]
    loader = WindowDataLoader(
        dataset, seed=training["seed"], accumulation=training["gradient_accumulation_steps"], **cfg["dataloader"],
    )
    if training["total_steps"] is None:
        training["total_steps"] = training["num_epochs"] * loader.updates_per_epoch
    positive_int(training["total_steps"], "total_steps")
    return loader


def train_policy(cfg, *, checkpoint=None):
    """Train a policy or a temporal VAE on aligned demonstration windows."""
    from dexmani_policy.models.build import build_policy
    from dexmani_policy.training.optimization import build_optimizer
    from dexmani_policy.training.trainer import Trainer

    dataset = build_dataset(cfg)
    loader = prepare_training(cfg, dataset, resume=checkpoint is not None)

    training = cfg["training"]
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
