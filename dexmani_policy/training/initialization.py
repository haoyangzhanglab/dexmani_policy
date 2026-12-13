import logging
from pathlib import Path

import torch
from omegaconf import open_dict

from dexmani_policy.agents.obs_encoder.interaction.correspondence import (
    ContactCoordinationEncoder,
)
from dexmani_policy.agents.obs_encoder.rgb.build import resolve_rgb_config
from dexmani_policy.agents.policies.base import instantiate_policy
from dexmani_policy.agents.policies.cola_flow import CoLAFlow
from dexmani_policy.agents.policies.cordvip import CordViP
from dexmani_policy.agents.policies.dqrise import DQRISE
from dexmani_policy.common.checkpoint import load_checkpoint, module_state
from dexmani_policy.common.config import (
    arm_hand_dims,
    dexjoco_observation_processing,
)
from dexmani_policy.common.normalizer import FieldNormalizer, fit_mean_std
from dexmani_policy.training.data import fit_normalizer


def load_rgb_weights(encoder, name, source):
    if source is None:
        if encoder.tune_mode in {"freeze", "lora"}:
            raise ValueError("Set initialization.rgb for a frozen or LoRA backbone, or use tune_mode=full")
        return
    if name == "resnet":
        import torchvision

        pretrained = getattr(torchvision.models, encoder.model_name)(weights=source)
        trunk = torch.nn.Sequential(*list(pretrained.children())[:-2])
        # GroupNorm uses ResNet's convolution and affine parameters, without BatchNorm's buffers.
        state = dict(trunk.named_parameters()) if encoder.norm_mode == "group_norm" else trunk.state_dict()
        encoder.backbone.load_state_dict(state, strict=True)
        return

    backbone = encoder.backbone.get_base_model() if encoder.tune_mode == "lora" else encoder.backbone
    if name == "dinov3":
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        path = Path(source).expanduser()
        weights = (
            path / "model.safetensors" if path.is_dir()
            else hf_hub_download(source, "model.safetensors")
        )
        source_state = load_file(str(weights))
    else:
        from transformers import AutoModel, SiglipVisionModel

        model_class = AutoModel if name == "dino" else SiglipVisionModel
        pretrained, loading_info = model_class.from_pretrained(
            source, config=backbone.config, torch_dtype=torch.float32, output_loading_info=True,
        )
        if loading_info["missing_keys"]:
            raise ValueError(f"Pretrained RGB weights are missing configured parameters: {loading_info['missing_keys']}")
        source_state = pretrained.state_dict()
    if encoder.tune_mode == "lora":
        state = backbone.state_dict()
        # PEFT wraps adapted Linear parameters in base_layer and keeps separate adapter weights.
        base_keys = {key: key.replace(".base_layer.", ".") for key in state if ".lora_" not in key}
        if set(base_keys.values()) != source_state.keys():
            raise ValueError("Pretrained RGB parameters do not match the configured architecture")
        state.update({key: source_state[source_key] for key, source_key in base_keys.items()})
        source_state = state
    backbone.load_state_dict(source_state, strict=True)


def create_policy(cfg, dataset, *, inherited=None):
    encoder = cfg.agent.get("encoder", {})
    name = encoder.get("rgb_backbone_name")
    if name is not None:
        source = cfg.initialization.rgb
        with open_dict(encoder):
            encoder.rgb_backbone_config = resolve_rgb_config(name, encoder.get("rgb_backbone_config"), source)

    model = instantiate_policy(cfg)
    if name is not None:
        load_rgb_weights(model.obs_encoder.rgb_encoder, name, source)
    fit_normalizer(dataset, model.normalizer, cfg.normalization, inherited=inherited, center_rotvec=model.center_rotvec)
    return model.to(device=cfg.training.device, dtype=torch.float32)


def pretrained_fields(state, dims, modes):
    return {key: module_state(state, f"fields.{key}") for key in dims if modes[key] != "identity"}


def initialize_cordvip(cfg, dataset):
    prior = torch.load(Path(cfg.initialization.encoder).expanduser(), map_location="cpu", weights_only=True)
    if prior["task_name"] == cfg.task_name:
        sources = set(prior["train_episode_ids"])
        store = dataset.episode_store
        held_out = sources & store.source_groups(dataset.val_mask)
        if held_out:
            raise ValueError(f"CordViP encoder was trained on {len(held_out)} held-out policy sources")
        extra = sources - store.source_groups(dataset.train_mask)
        if extra:
            logging.getLogger(__name__).warning(
                "CordViP pretraining used %d sources outside the policy training split", len(extra),
            )
    else:
        logging.getLogger(__name__).warning(
            "Using %s CordViP encoder for policy task %s", prior["task_name"], cfg.task_name,
        )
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
    checkpoint = load_checkpoint(Path(cfg.initialization.action_vae).expanduser())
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
    model.latent_normalizer = FieldNormalizer(*fit_mean_std(means), key="latent")
    return model


def initialize_dqrise(cfg, dataset):
    from dexmani_policy.training.pretrain.action_repr.codebook import load_codebook

    if cfg.normalization.action != "limits":
        raise ValueError("DQ-RISE requires the codebook's limits normalization")
    if cfg.initialization.codebook is None:
        raise ValueError("DQ-RISE training requires initialization.codebook")
    store = dataset.episode_store
    _, hand_dim = arm_hand_dims(cfg.normalization_dims.action)
    poses, hand_scale, hand_offset = load_codebook(
        cfg.initialization.codebook, hand_dim=hand_dim, task_name=cfg.task_name,
        train_sources=store.source_groups(dataset.train_mask), val_sources=store.source_groups(dataset.val_mask),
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


def initialize_fresh_policy(cfg, dataset, policy_class):
    if issubclass(policy_class, CordViP) and cfg.initialization.encoder is not None:
        return initialize_cordvip(cfg, dataset)
    if issubclass(policy_class, CoLAFlow):
        return initialize_latent_policy(cfg, dataset)
    if issubclass(policy_class, DQRISE):
        return initialize_dqrise(cfg, dataset)
    return create_policy(cfg, dataset)
