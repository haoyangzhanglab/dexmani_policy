"""Initialize a new policy from training demonstrations and optional pretrained components."""

from pathlib import Path

import numpy as np
import torch

from dexmani_policy.agents.build import build_policy
from dexmani_policy.common.actions import arm_hand_dims
from dexmani_policy.common.io import load_checkpoint, module_state
from dexmani_policy.common.normalizer import FieldNormalizer, fit_mean_std
from dexmani_policy.common.observations import dexjoco_observation_processing


def initialize_policy(cfg, dataset):
    """Each prior sets its architecture and coordinates before the common policy build."""
    sources = cfg.get("initialization", {})
    if sources.get("encoder") is not None:
        return initialize_cordvip(cfg, dataset)
    if "action_vae" in sources:
        return initialize_latent_policy(cfg, dataset)
    if "codebook" in sources:
        return initialize_dqrise(cfg, dataset)
    return build_normalized_policy(cfg, dataset)


def build_normalized_policy(cfg, dataset, *, inherited=None):
    """Fit new fields on the training split, preserving the coordinates of any prior."""
    encoder = cfg["agent"].get("encoder", {})
    name = encoder.get("rgb_backbone_name")
    if name:
        from dexmani_policy.agents.encoders.rgb.backbone import resolve_rgb_config

        source = cfg["initialization"]["rgb"]
        encoder["rgb_backbone_config"] = resolve_rgb_config(name, encoder.get("rgb_backbone_config"), source)

    # Construct all layers before loading RGB weights to preserve seeded initialization.
    model = build_policy(cfg)
    if name:
        rgb = model.obs_encoder.rgb_encoder
        if source is not None:
            rgb.load_pretrained(source)
        elif rgb.tune_mode != "full":
            raise ValueError("Set initialization.rgb for a frozen or LoRA backbone, or use tune_mode=full")
    dataset.fit_normalizer(model.normalizer, inherited=inherited, center_rotvec=model.center_rotvec)
    return model.to(device=cfg["training"]["device"], dtype=torch.float32)


def normalizer_states(state, keys):
    return {key: module_state(state, f"fields.{key}") for key in keys}


def initialize_cordvip(cfg, dataset):
    from dexmani_policy.agents.encoders.cordvip import ContactCoordinationEncoder

    prior = load_checkpoint(cfg["initialization"]["encoder"])
    dataset.check_pretraining_sources("CordViP encoder", prior["task_name"], set(prior["train_episode_ids"]))
    processing = cfg["data_processing"] or {}
    # Keep the coordinate system in which the encoder was trained.
    for key in ContactCoordinationEncoder.input_dims:
        if prior["data_processing"].get(key) != processing.get(key):
            raise ValueError(f"CordViP encoder and policy dataset differ in {key} preprocessing")
        cfg["normalization"][key] = prior["normalization"][key]
    inherited = normalizer_states(prior["normalizer_state"], ContactCoordinationEncoder.input_dims)
    model = build_normalized_policy(cfg, dataset, inherited=inherited)
    model.obs_encoder.interaction_encoder.load_state_dict(prior["encoder_state"])
    return model


def iter_posterior_means(model, dataset, obs_keys):
    """Encode every training window for latent scaling, reading only the VAE inputs."""
    device = model.normalizer["action"].scale.device
    batch_size = 256 if obs_keys else 1024
    keys = [dataset.action_key, *obs_keys]
    for start in range(0, len(dataset), batch_size):
        indices = np.arange(start, min(start + batch_size, len(dataset)))
        batch, _, _ = dataset.read(indices, keys)
        actions = torch.as_tensor(batch[dataset.action_key], device=device)
        frames = None
        if obs_keys:
            obs = {key: torch.as_tensor(batch[key], device=device) for key in obs_keys}
            frames = model.preprocess_obs(obs)
        yield model.posterior_mean(actions, frames).flatten(0, 1)


def initialize_latent_policy(cfg, dataset):
    checkpoint = load_checkpoint(cfg["initialization"]["action_vae"])
    saved = checkpoint["effective_config"]
    for key in (
        "task_name", "train_group", "training_windows", "action_key",
        "control_dt_s", "horizon", "n_obs_steps", "n_action_steps",
    ):
        if cfg[key] != saved[key]:
            raise ValueError(f"Action VAE and policy differ in {key}")
    agent = cfg["agent"]
    if agent["center_rotvec"] != saved["agent"]["center_rotvec"]:
        raise ValueError("Action VAE and policy use different rotation references")
    obs_keys = saved["dataset"]["sensor_modalities"]
    agent["vae"] = saved["agent"]["vae"]
    if obs_keys:
        agent["vae_encoder"] = saved["agent"]["encoder"]
        if dexjoco_observation_processing(cfg["data_processing"], obs_keys) != saved["data_processing"]:
            raise ValueError("Action VAE and policy use different observation processing")
        if agent["encoder"]["pc_dim"] < agent["vae_encoder"]["pc_dim"]:
            raise ValueError("XYZRGB action VAE requires agent.encoder.pc_dim=6 in the policy")
        cfg["normalization"]["proprio"] = saved["normalization"]["proprio"]
    cfg["normalization"]["action"] = saved["normalization"]["action"]

    state = checkpoint["model_state"]
    inherited = normalizer_states(module_state(state, "normalizer"), saved["normalization_dims"])
    model = build_normalized_policy(cfg, dataset, inherited=inherited)
    if obs_keys:
        model.vae_encoder.load_state_dict(module_state(state, "obs_encoder"))
    model.action_vae.load_state_dict(module_state(state, "action_decoder"))
    means = iter_posterior_means(model, dataset, obs_keys)
    model.latent_normalizer = FieldNormalizer(*fit_mean_std(means))
    model.latent_normalizer.validate("latent")
    return model


def initialize_dqrise(cfg, dataset):
    from dexmani_policy.agents.action_repr.codebook import LEARNED_RVQ_WEIGHTS

    if cfg["normalization"]["action"] != "limits":
        raise ValueError("DQ-RISE requires the codebook's limits normalization")
    _, hand_dim = arm_hand_dims(cfg["agent"]["action_dim"])
    with np.load(Path(cfg["initialization"]["codebook"]).expanduser(), allow_pickle=False) as data:
        learned = LEARNED_RVQ_WEIGHTS[data["codebook_export"].item()]
        poses = torch.from_numpy(data["hand_prototypes"])
        scale = torch.from_numpy(data["hand_normalizer_scale"])
        offset = torch.from_numpy(data["hand_normalizer_offset"])
        used = set(data["train_episode_ids"].tolist())
        if learned:  # XHand selects its table by validation MAE.
            used.update(data["val_episode_ids"].tolist())
        dataset.check_pretraining_sources("VQ codebook", data["task_name"].item(), used)
    if poses.ndim != 2 or poses.shape[1] != hand_dim or len(poses) == 0:
        raise ValueError(f"Hand codebook requires hand_prototypes shape [K>0,{hand_dim}]")
    if scale.shape != (hand_dim,) or offset.shape != (hand_dim,):
        raise ValueError(f"Hand normalizer requires {hand_dim} scales and offsets")
    if any(value.is_complex() or value.dtype == torch.bool for value in (poses, scale, offset)):
        raise ValueError("Hand codebook requires real numeric values")
    poses, scale, offset = poses.float(), scale.float(), offset.float()
    if not all(torch.isfinite(value).all() for value in (poses, scale, offset)) or (scale == 0).any():
        raise ValueError("Hand poses and affine parameters must be finite with nonzero joint scales")

    cfg["agent"]["num_codes"] = len(poses)
    model = build_normalized_policy(cfg, dataset)
    model.hand_codebook.hand_prototypes.copy_(poses)
    # Keep the arm in the policy's reference frame and the hand in the codebook's coordinates.
    action = model.normalizer["action"]
    action.scale[model.arm_dim:].copy_(scale)
    action.offset[model.arm_dim:].copy_(offset)
    return model
