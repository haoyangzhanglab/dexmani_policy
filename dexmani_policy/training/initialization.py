import logging
from pathlib import Path

import torch
from omegaconf import open_dict

from dexmani_policy.agents.obs_encoder.interaction.correspondence import (
    ContactCoordinationEncoder,
)
from dexmani_policy.agents.obs_encoder.rgb.build import resolve_rgb_config
from dexmani_policy.agents.policies.cola_flow import CoLAFlow
from dexmani_policy.agents.policies.cordvip import CordViP
from dexmani_policy.agents.policies.dqrise import DQRISE
from dexmani_policy.common.checkpoint import load_checkpoint
from dexmani_policy.common.config import (
    arm_hand_dims,
    dexjoco_observation_processing,
    instantiate_policy,
)
from dexmani_policy.common.normalizer import FieldNormalizer, fit_mean_std
from dexmani_policy.training.data import (
    episode_sources,
    fit_action_normalizer,
    fit_observation_normalizer,
)


def prepare_warm_start(cfg):
    path = Path(cfg.initialization.policy).expanduser().resolve()
    checkpoint = load_checkpoint(path)
    saved = checkpoint.effective_config
    print(
        f"[Warm Start] {path} supplies {saved['agent']['_target_']}, action/observation semantics, "
        "time windows and normalization. Checkpoint settings take precedence over recipe overrides."
    )
    for key in ("agent", "horizon", "n_obs_steps", "n_action_steps", "normalization", "action_key"):
        cfg[key] = saved[key]
    # Keep the new training split and augmentation, including RGB color jitter.
    with open_dict(cfg.dataset):
        for key in (
            "_target_", "sensor_modalities", "pc_dim", "point_cloud_key",
            "rgb_preprocess_size", "rgb_random_crop_size",
        ):
            if key in saved["dataset"]:
                cfg.dataset[key] = saved["dataset"][key]
            else:
                cfg.dataset.pop(key, None)
    cfg.initialization = {"policy": str(path)}
    return checkpoint


def inherit_vae_sources(cfg, dataset, saved):
    # Source IDs are local to one DexJoCo task and randomization group.
    for key in ("task_name", "train_group"):
        if cfg[key] != saved[key]:
            raise ValueError(f"Action VAE and latent policy checkpoints require the same {key}")
    extra = set(saved["initialization"].get("extra_train_sources", ()))
    if cfg.initialization.policy is not None:
        # Warm starts can change the split. Keep sources no longer in the training windows.
        extra.update(row[0] for row in saved["training_windows"]["episodes"])
        extra.difference_update(row[0] for row in cfg.training_windows.episodes)
    elif cfg.training_windows != saved["training_windows"]:
        raise ValueError("Action VAE and policy differ in training_windows")
    if extra:
        sources = episode_sources(dataset.episode_store)
        overlap = extra.intersection(source for source, held_out in zip(sources, dataset.val_mask) if held_out)
        if overlap:
            raise ValueError(f"Checkpoint trained on held-out demonstration sources: {sorted(overlap)}")
        with open_dict(cfg.initialization):
            cfg.initialization.extra_train_sources = sorted(extra)


def load_rgb_weights(encoder, name, source):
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


def create_policy(cfg):
    rgb_source = cfg.initialization.get("rgb")
    encoder = cfg.agent.get("encoder", {})
    name = encoder.get("rgb_backbone_name")
    if name is None:
        return instantiate_policy(cfg)
    rgb = dict(encoder.get("rgb_backbone_config") or {})
    if rgb.get("architecture") is None and name in ("dino", "siglip"):
        if rgb_source is None:
            raise ValueError("Fresh HF RGB requires initialization.rgb or an explicit architecture")
        from transformers import AutoConfig, SiglipVisionConfig

        config_class = SiglipVisionConfig if name == "siglip" else AutoConfig
        rgb["architecture"] = config_class.from_pretrained(rgb_source).to_dict()
    with open_dict(encoder):
        encoder.rgb_backbone_config = resolve_rgb_config(name, rgb)
    model = instantiate_policy(cfg)
    rgb_encoder = model.obs_encoder.rgb_encoder
    if rgb_source is not None:
        load_rgb_weights(rgb_encoder, name, rgb_source)
    elif rgb_encoder.tune_mode in {"freeze", "lora"}:
        raise ValueError(
            "Fresh RGB training with tune_mode=freeze or lora would freeze a random backbone; "
            "set initialization.rgb to pretrained weights or "
            "agent.encoder.rgb_backbone_config.tune_mode=full to train from scratch"
        )
    return model


def load_cordvip_encoder(model, cfg, dataset):
    prior = torch.load(Path(cfg.initialization.encoder).expanduser(), map_location="cpu", weights_only=True)
    if prior["task_name"] == cfg.task_name:
        sources = set(prior["train_source_episodes"])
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
    state = prior["normalizer_state"]
    affines = {}
    # Reuse the normalization coordinate system in which the encoder was trained.
    with open_dict(cfg.normalization):
        for key in ContactCoordinationEncoder.input_dims:
            if prior["data_processing"].get(key) != processing.get(key):
                raise ValueError(f"CordViP encoder and policy dataset differ in {key} preprocessing")
            mode = prior["normalization"][key]
            cfg.normalization[key] = mode
            if mode != "identity":
                affines[key] = {name: state[f"fields.{key}.{name}"] for name in ("scale", "offset")}
    model.obs_encoder.interaction_encoder.load_state_dict(prior["encoder_state"], strict=True)
    return affines


def load_action_vae(cfg, dataset):
    if cfg.initialization.action_vae is None:
        raise ValueError("Latent flow training requires initialization.action_vae")
    checkpoint = load_checkpoint(Path(cfg.initialization.action_vae).expanduser())
    saved = checkpoint.effective_config
    inherit_vae_sources(cfg, dataset, saved)
    for key in ("action_key", "control_dt_s", "horizon", "n_obs_steps", "n_action_steps"):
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
    return checkpoint


def initialize_latent_actions(model, checkpoint, dataset, device):
    from dexmani_policy.training.pretrain.action_repr.temporal_vae import vae_batches

    state = checkpoint.model_state
    obs_keys = checkpoint.effective_config["dataset"]["sensor_modalities"]
    if obs_keys:
        model.vae_encoder.load_state_dict({
            k.removeprefix("obs_encoder."): v for k, v in state.items() if k.startswith("obs_encoder.")
        })
    model.action_vae.load_state_dict({
        k.removeprefix("action_decoder."): v for k, v in state.items() if k.startswith("action_decoder.")
    })
    # Standardize each latent channel over all training windows and segments.
    means = (
        model.posterior_mean(actions, model.preprocess_obs(obs)).flatten(0, 1)
        for actions, obs in vae_batches(dataset, obs_keys, device)
    )
    model.latent_normalizer = FieldNormalizer(*fit_mean_std(means), key="latent")


def initialize_fresh_policy(cfg, dataset, policy_class):
    codebook = None
    vae = load_action_vae(cfg, dataset) if issubclass(policy_class, CoLAFlow) else None
    if issubclass(policy_class, DQRISE):
        from dexmani_policy.training.pretrain.action_repr.codebook import load_codebook

        if cfg.normalization.action != "limits":
            raise ValueError("DQ-RISE requires the codebook's limits normalization")
        if cfg.initialization.codebook is None:
            raise ValueError("Fresh DQ-RISE training requires initialization.codebook")
        store = dataset.episode_store
        _, hand_dim = arm_hand_dims(cfg.normalization_dims.action)
        codebook = load_codebook(
            cfg.initialization.codebook, hand_dim=hand_dim, task_name=cfg.task_name,
            train_sources=store.source_groups(dataset.train_mask), val_sources=store.source_groups(dataset.val_mask),
        )
        with open_dict(cfg.agent):
            cfg.agent.num_codes = len(codebook[0])

    model = create_policy(cfg)
    affines = None
    if isinstance(model, CordViP) and cfg.initialization.encoder is not None:
        affines = load_cordvip_encoder(model, cfg, dataset)
    elif vae is not None:
        affines = {
            key: {name: vae.model_state[f"normalizer.fields.{key}.{name}"] for name in ("scale", "offset")}
            for key in vae.effective_config["normalization_dims"] if cfg.normalization[key] != "identity"
        }
    model.configure_normalizer(cfg.normalization_dims, cfg.normalization)
    fit_observation_normalizer(dataset, model.normalizer, cfg.normalization, inherited_affines=affines)
    if vae is None:
        fit_action_normalizer(dataset, model.normalizer, mode=cfg.normalization.action, center_rotvec=model.center_rotvec)
    if codebook is not None:
        poses, hand_scale, hand_offset = codebook
        model.hand_codebook.hand_prototypes.copy_(poses)
        # Keep the arm in the policy's reference frame and the hand in the codebook's coordinates.
        action = model.normalizer["action"]
        action.scale[model.arm_dim:].copy_(hand_scale)
        action.offset[model.arm_dim:].copy_(hand_offset)
    model.to(device=cfg.training.device, dtype=torch.float32)
    if vae is not None:
        initialize_latent_actions(model, vae, dataset, cfg.training.device)
    return model
