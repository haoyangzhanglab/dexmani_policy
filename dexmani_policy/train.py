"""Train a policy, action representation or observation encoder with a Hydra recipe."""

from pathlib import Path

import hydra
from hydra.utils import get_class, get_method, instantiate
from omegaconf import OmegaConf

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.common.validation import positive_int

CONFIG_ROOT = Path(__file__).resolve().with_name("config")


def load_config(config, overrides=()):
    """Compose a recipe for interactive inspection without starting a run."""
    with hydra.initialize_config_dir(config_dir=str(CONFIG_ROOT), version_base=None):
        return hydra.compose(config_name=config, overrides=list(overrides))


def build_dataset(cfg):
    """Build the input windows without opening a simulator or creating a run."""
    options = cfg["dataset"]
    policy_cfg = cfg["policy"]
    policy = get_class(policy_cfg["_target_"])
    action_key = cfg["action_key"]
    for component in (policy, get_class(cfg["env_runner"]["_target_"])):
        if action_key not in component.supported_action_keys:
            raise ValueError(f"{component.__name__} does not support {action_key=}")
    encoder = policy_cfg["encoder"]
    modalities = options["sensor_modalities"]
    if encoder.get("use_tactile") is False:
        modalities = [key for key in modalities if key != "finger_tactile_force"]
    return instantiate(
        options, zarr_path=cfg["zarr_path"], action_key=action_key, horizon=cfg["horizon"],
        n_obs_steps=cfg["n_obs_steps"], n_action_steps=cfg["n_action_steps"],
        sensor_modalities=modalities, mask_action_padding=policy.mask_action_padding,
        pc_dim=encoder.get("pc_dim"), _convert_="all",
    )


def prepare_training(cfg, dataset, *, resume):
    """Bind the training split and step schedule to a fresh or resumed run."""
    import torch

    from dexmani_policy.dataset.loader import SequenceDataLoader

    training = cfg["training"]
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = training.get("cudnn_benchmark", True)
    store = dataset.episode_store
    store.check_task(cfg["task_name"])
    cfg["zarr_path"] = store.path
    print(
        f"[Dataset] {Path(store.path).name}: train sources={len(dataset.sources['train_episode_ids'])}, "
        f"val sources={len(dataset.sources['val_episode_ids'])}, windows={len(dataset):,}, "
        f"fields={', '.join(store.data)}"
    )

    metadata = dataset.training_metadata()
    if resume:
        for key, value in metadata.items():
            if key == "control_dt_s":
                validate_control_dt(value, cfg[key])
            elif cfg[key] != value:
                raise ValueError(f"Training dataset changed on resume: {key}")
    else:
        cfg.update(metadata)

    loader = SequenceDataLoader(
        dataset, seed=training["seed"], accumulation=training["gradient_accumulation_steps"], **cfg["dataloader"],
    )
    if training["total_steps"] is None:
        training["total_steps"] = training["num_epochs"] * loader.updates_per_epoch
    positive_int(training["total_steps"], "total_steps")
    return loader


def train_policy(cfg, *, checkpoint=None):
    """Train a policy or a temporal VAE on aligned demonstration windows."""
    from dexmani_policy.policy.base_policy import build_policy
    from dexmani_policy.training.optimization import build_optimizer
    from dexmani_policy.training.trainer import Trainer

    dataset = build_dataset(cfg)
    loader = prepare_training(cfg, dataset, resume=checkpoint is not None)
    training = cfg["training"]
    if checkpoint is None:
        cfg["dataset"]["sensor_modalities"] = dataset.sensor_modalities
        cfg["normalization"] = {key: cfg["normalization"][key] for key in dataset.shape_meta}
        initialize = get_method(cfg["initialization"]["_target_"])
        policy = initialize(cfg, dataset)
    else:
        policy = build_policy(cfg, state_dict=checkpoint["model_state"]).to(training["device"])

    if policy.requires_ema_for_loss and not training["use_ema"]:
        raise ValueError(f"{type(policy).__name__} requires training.use_ema=true")
    policy.train()
    optimizer = build_optimizer(policy, **cfg["optimizer"])
    Trainer(cfg, policy, loader, optimizer, checkpoint=checkpoint).train()


@hydra.main(version_base=None, config_path=str(CONFIG_ROOT))
def main(cfg):
    from dexmani_policy.common.runtime import set_seed

    train = get_method(cfg._target_)
    cfg = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    directory = Path(cfg["workspace"]["output_dir"]).expanduser().resolve()
    for name in ("config.yaml", "metrics.jsonl", "encoder.pt", "codebook.npz"):
        if (directory / name).exists():
            raise FileExistsError(f"Training output already exists: {directory / name}")
    cfg["workspace"]["output_dir"] = str(directory)
    set_seed(cfg["training"]["seed"])
    train(cfg)


if __name__ == "__main__":
    main()
