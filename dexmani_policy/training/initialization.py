import torch
from omegaconf import open_dict

from dexmani_policy.agents.obs_encoder.cordvip import ContactCoordinationEncoder
from dexmani_policy.agents.obs_encoder.rgb.build import resolve_rgb_config
from dexmani_policy.agents.policies.base import instantiate_policy
from dexmani_policy.common.checkpoint import load_checkpoint, module_state
from dexmani_policy.common.config import (
    arm_hand_dims,
    dexjoco_observation_processing,
)
from dexmani_policy.common.normalizer import FieldNormalizer, fit_mean_std
from dexmani_policy.datasets.split import check_pretraining_sources
from dexmani_policy.training.data import fit_normalizer


def create_policy(cfg, dataset, *, inherited=None):
    encoder = cfg.agent.get("encoder", {})
    name = encoder.get("rgb_backbone_name")
    if name is not None:
        source = cfg.initialization.rgb
        with open_dict(encoder):
            encoder.rgb_backbone_config = resolve_rgb_config(name, encoder.get("rgb_backbone_config"), source)

    model = instantiate_policy(cfg)
    if name is not None:
        rgb = model.obs_encoder.rgb_encoder
        if source is not None:
            rgb.load_pretrained(source)
        elif rgb.tune_mode != "full":
            raise ValueError("Set initialization.rgb for a frozen or LoRA backbone, or use tune_mode=full")
    fit_normalizer(dataset, model.normalizer, cfg.normalization, inherited=inherited, center_rotvec=model.center_rotvec)
    return model.to(device=cfg.training.device, dtype=torch.float32)


def pretrained_fields(state, dims, modes):
    return {key: module_state(state, f"fields.{key}") for key in dims if modes[key] != "identity"}


def initialize_cordvip(cfg, dataset):
    prior = load_checkpoint(cfg.initialization.encoder)
    check_pretraining_sources(dataset, "CordViP encoder", prior["task_name"], set(prior["train_episode_ids"]))
    processing = cfg.data_processing or {}
    # Keep the coordinate system in which the encoder was trained.
    for key in ContactCoordinationEncoder.input_dims:
        if prior["data_processing"].get(key) != processing.get(key):
            raise ValueError(f"CordViP encoder and policy dataset differ in {key} preprocessing")
        cfg.normalization[key] = prior["normalization"][key]
    inherited = pretrained_fields(prior["normalizer_state"], ContactCoordinationEncoder.input_dims, cfg.normalization)
    model = create_policy(cfg, dataset, inherited=inherited)
    model.obs_encoder.interaction_encoder.load_state_dict(prior["encoder_state"])
    return model


def initialize_latent_policy(cfg, dataset):
    from dexmani_policy.training.pretrain.action_repr.temporal_vae import vae_batches

    if cfg.initialization.action_vae is None:
        raise ValueError("Latent flow training requires initialization.action_vae")
    checkpoint = load_checkpoint(cfg.initialization.action_vae)
    saved = checkpoint["effective_config"]
    for key in (
        "task_name", "train_group", "training_windows", "action_key",
        "control_dt_s", "horizon", "n_obs_steps", "n_action_steps",
    ):
        if cfg[key] != saved[key]:
            raise ValueError(f"Action VAE and policy differ in {key}")
    if cfg.agent.center_rotvec != saved["agent"]["center_rotvec"]:
        raise ValueError("Action VAE and policy use different rotation references")
    with open_dict(cfg.agent):
        cfg.agent.vae = saved["agent"]["vae"]
        obs_keys = saved["dataset"]["sensor_modalities"]
        if obs_keys:
            if dexjoco_observation_processing(cfg.data_processing, obs_keys) != saved["data_processing"]:
                raise ValueError("Action VAE and policy use different observation processing")
            cfg.agent.vae_encoder = saved["agent"]["encoder"]
            if cfg.agent.encoder.pc_dim < cfg.agent.vae_encoder.pc_dim:
                raise ValueError("XYZRGB action VAE requires agent.encoder.pc_dim=6 in the policy")
            cfg.normalization.proprio = saved["normalization"]["proprio"]
    cfg.normalization.action = saved["normalization"]["action"]

    state = checkpoint["model_state"]
    inherited = pretrained_fields(module_state(state, "normalizer"), saved["normalization_dims"], cfg.normalization)
    model = create_policy(cfg, dataset, inherited=inherited)
    if obs_keys:
        model.vae_encoder.load_state_dict(module_state(state, "obs_encoder"))
    model.action_vae.load_state_dict(module_state(state, "action_decoder"))
    # Standardize each latent channel over all training windows and segments.
    means = (
        model.posterior_mean(actions, model.preprocess_obs(obs)).flatten(0, 1)
        for actions, obs in vae_batches(dataset, obs_keys, cfg.training.device)
    )
    model.latent_normalizer = FieldNormalizer(*fit_mean_std(means))
    model.latent_normalizer.validate("latent")
    return model


def initialize_dqrise(cfg, dataset):
    from dexmani_policy.training.pretrain.action_repr.codebook import load_codebook

    if cfg.normalization.action != "limits":
        raise ValueError("DQ-RISE requires the codebook's limits normalization")
    if cfg.initialization.codebook is None:
        raise ValueError("DQ-RISE training requires initialization.codebook")
    _, hand_dim = arm_hand_dims(cfg.normalization_dims.action)
    poses, hand_scale, hand_offset = load_codebook(
        cfg.initialization.codebook, hand_dim=hand_dim, dataset=dataset,
    )
    with open_dict(cfg.agent):
        cfg.agent.num_codes = len(poses)
    model = create_policy(cfg, dataset)
    model.hand_codebook.hand_prototypes.copy_(poses)
    # Keep the arm in the policy's reference frame and the hand in the codebook's coordinates.
    action = model.normalizer["action"]
    action.scale[model.arm_dim:].copy_(hand_scale)
    action.offset[model.arm_dim:].copy_(hand_offset)
    return model


def initialize_fresh_policy(cfg, dataset):
    """Only fresh runs read the pretraining sources declared by their recipe."""
    sources = cfg.get("initialization", {})
    if sources.get("encoder") is not None:
        return initialize_cordvip(cfg, dataset)
    if "action_vae" in sources:
        return initialize_latent_policy(cfg, dataset)
    if "codebook" in sources:
        return initialize_dqrise(cfg, dataset)
    return create_policy(cfg, dataset)
