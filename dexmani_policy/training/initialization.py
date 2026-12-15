"""Initialize a new policy from training demonstrations and optional pretrained components."""

import logging
from pathlib import Path

import numpy as np
import torch

from dexmani_policy.common.actions import arm_hand_dims
from dexmani_policy.common.io import load_checkpoint, module_state
from dexmani_policy.common.normalizer import FieldNormalizer, fit_mean_std
from dexmani_policy.common.observations import dexjoco_observation_processing
from dexmani_policy.policy.base_policy import build_policy

logger = logging.getLogger(__name__)


def check_pretraining_sources(dataset, name, task_name, sources):
    """Count both fitting and model selection against the policy's training budget."""
    task = dataset.episode_store.attrs["task_name"]
    if task_name != task:
        logger.warning("Using %s from %s for policy task %s", name, task_name, task)
        return
    held_out = sources.intersection(dataset.sources["val_episode_ids"])
    if held_out:
        raise ValueError(f"{name} used {len(held_out)} held-out policy sources")
    extra = sources.difference(dataset.sources["train_episode_ids"])
    if extra:
        logger.warning("%s used %d sources outside the policy training split", name, len(extra))


def build_normalized_policy(cfg, dataset, *, inherited=None):
    """Fit new fields on the training split, preserving the coordinates of any prior."""
    source = cfg["initialization"].get("rgb")
    if "rgb" in dataset.sensor_modalities:
        rgb = cfg["policy"]["encoder"]["rgb"]
        if source is None and rgb["tune_mode"] != "full":
            raise ValueError("Frozen and LoRA backbones require initialization.rgb")
        if rgb["name"] in ("dinov2", "siglip") and "architecture" not in rgb:
            from transformers import AutoConfig, SiglipVisionConfig

            config_class = SiglipVisionConfig if rgb["name"] == "siglip" else AutoConfig
            rgb["architecture"] = config_class.from_pretrained(source).to_diff_dict()

    # Construct all layers before loading RGB weights to preserve seeded initialization.
    model = build_policy(cfg)
    if source is not None:
        model.obs_encoder.rgb_encoder.load_pretrained(source)
    dataset.fit_normalizer(model.normalizer, inherited=inherited, center_rotvec=model.center_rotvec)
    return model.to(device=cfg["training"]["device"], dtype=torch.float32)


def normalizer_states(state, keys):
    return {key: module_state(state, key) for key in keys}


def initialize_cordvip(cfg, dataset):
    source = cfg["initialization"]["encoder"]
    if source is None:
        return build_normalized_policy(cfg, dataset)
    prior = load_checkpoint(source)
    check_pretraining_sources(dataset, "CordViP encoder", prior["task_name"], set(prior["train_episode_ids"]))
    processing = cfg["data_processing"] or {}
    # Keep the coordinate system in which the encoder was trained.
    for key in dataset.sensor_modalities:
        if prior["data_processing"].get(key) != processing.get(key):
            raise ValueError(f"CordViP encoder and policy dataset differ in {key} preprocessing")
        cfg["normalization"][key] = prior["normalization"][key]
    inherited = normalizer_states(prior["normalizer_state"], dataset.sensor_modalities)
    model = build_normalized_policy(cfg, dataset, inherited=inherited)
    model.obs_encoder.load_state_dict(prior["encoder_state"])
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
    policy_cfg = cfg["policy"]
    if policy_cfg["center_rotvec"] != saved["policy"]["center_rotvec"]:
        raise ValueError("Action VAE and policy use different rotation references")
    obs_keys = saved["dataset"]["sensor_modalities"]
    policy_cfg["vae"] = saved["policy"]["vae"]
    if obs_keys:
        policy_cfg["vae_encoder"] = saved["policy"]["encoder"]
        if dexjoco_observation_processing(cfg["data_processing"], obs_keys) != saved["data_processing"]:
            raise ValueError("Action VAE and policy use different observation processing")
        if policy_cfg["encoder"]["pc_dim"] < policy_cfg["vae_encoder"]["pc_dim"]:
            raise ValueError("XYZRGB action VAE requires policy.encoder.pc_dim=6 in the policy")
        cfg["normalization"]["proprio"] = saved["normalization"]["proprio"]
    cfg["normalization"]["action"] = saved["normalization"]["action"]

    state = checkpoint["model_state"]
    inherited = normalizer_states(module_state(state, "normalizer"), saved["shape_meta"])
    model = build_normalized_policy(cfg, dataset, inherited=inherited)
    if obs_keys:
        model.vae_encoder.load_state_dict(module_state(state, "obs_encoder"))
    model.action_vae.load_state_dict(module_state(state, "action_decoder"))
    means = iter_posterior_means(model, dataset, obs_keys)
    model.latent_normalizer = FieldNormalizer(*fit_mean_std(means))
    model.latent_normalizer.validate("latent")
    return model


def initialize_dqrise(cfg, dataset):
    from dexmani_policy.model.action.codebook import LEARNED_RVQ_WEIGHTS

    if cfg["normalization"]["action"] != "limits":
        raise ValueError("DQ-RISE requires the codebook's limits normalization")
    _, hand_dim = arm_hand_dims(cfg["shape_meta"]["action"][-1])
    with np.load(Path(cfg["initialization"]["codebook"]).expanduser(), allow_pickle=False) as data:
        learned = LEARNED_RVQ_WEIGHTS[data["codebook_export"].item()]
        poses = torch.from_numpy(data["hand_prototypes"])
        scale = torch.from_numpy(data["hand_normalizer_scale"])
        offset = torch.from_numpy(data["hand_normalizer_offset"])
        used = set(data["train_episode_ids"].tolist())
        if learned:  # XHand selects its table by validation MAE.
            used.update(data["val_episode_ids"].tolist())
        check_pretraining_sources(dataset, "VQ codebook", data["task_name"].item(), used)
    if poses.ndim != 2 or poses.shape[1] != hand_dim or len(poses) == 0:
        raise ValueError(f"Hand codebook requires hand_prototypes shape [K>0,{hand_dim}]")
    if any(value.is_complex() or value.dtype == torch.bool for value in (poses, scale, offset)):
        raise ValueError("Hand codebook requires real numeric values")
    poses = poses.float()
    if not torch.isfinite(poses).all():
        raise ValueError("Hand prototypes must be finite")
    hand = FieldNormalizer(scale, offset)
    hand.validate("hand")
    if hand.scale.shape != (hand_dim,):
        raise ValueError(f"Hand normalizer requires {hand_dim} scales and offsets")

    cfg["policy"]["num_codes"] = len(poses)
    model = build_normalized_policy(cfg, dataset)
    model.hand_codebook.hand_prototypes.copy_(poses)
    # Keep the arm in the policy's reference frame and the hand in the codebook's coordinates.
    action = model.normalizer["action"]
    action.scale[model.arm_dim:].copy_(hand.scale)
    action.offset[model.arm_dim:].copy_(hand.offset)
    return model
