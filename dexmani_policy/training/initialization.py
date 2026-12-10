from pathlib import Path

import torch
from omegaconf import open_dict

from dexmani_policy.agents.obs_encoder.rgb.build import resolve_rgb_config
from dexmani_policy.common.checkpoint import load_checkpoint
from dexmani_policy.common.config import instantiate_policy
from dexmani_policy.training.data import (
    fit_action_normalizer,
    fit_observation_normalizer,
)


def prepare_rgb_config(agent, *, source=None, saved_agent=None):
    name = agent.get("rgb_backbone_name")
    if saved_agent is not None and name != saved_agent.get("rgb_backbone_name"):
        raise ValueError("Policy initialization requires the same RGB backbone")
    if name is None:
        return
    rgb = dict(agent.get("rgb_backbone_config") or {})
    if rgb.get("architecture") is None:
        if saved_agent is not None and name != "resnet":
            rgb["architecture"] = saved_agent["rgb_backbone_config"]["architecture"]
        elif name in ("dino", "siglip"):
            if source is None:
                raise ValueError("Fresh HF RGB requires initialization.rgb or an explicit architecture")
            from transformers import AutoConfig, SiglipVisionConfig

            config_class = SiglipVisionConfig if name == "siglip" else AutoConfig
            rgb["architecture"] = config_class.from_pretrained(source).to_dict()
    with open_dict(agent):
        agent.rgb_backbone_config = resolve_rgb_config(name, rgb)


def prepare_warm_start(cfg):
    path = Path(cfg.initialization.policy).expanduser().resolve()
    checkpoint = load_checkpoint(path)
    saved = checkpoint.effective_config
    saved_agent = saved["agent"]
    if cfg.agent._target_ != saved_agent["_target_"] or cfg.action_key != saved["action_key"]:
        raise ValueError("Policy initialization requires the same policy and action semantics")
    if cfg.agent.get("center_rotvec", False) != saved_agent.get("center_rotvec", False):
        raise ValueError("Policy initialization requires the same agent.center_rotvec setting")
    if "num_codes" in saved_agent:
        if cfg.initialization.codebook is not None:
            raise ValueError("Omit initialization.codebook when loading the table from initialization.policy")
        with open_dict(cfg.agent):
            cfg.agent.num_codes = saved_agent["num_codes"]
    cfg.normalization = saved["normalization"]
    cfg.initialization.policy = str(path)
    prepare_rgb_config(cfg.agent, saved_agent=saved_agent)
    return checkpoint


def create_policy(cfg):
    rgb_source = cfg.initialization.get("rgb")
    prepare_rgb_config(cfg.agent, source=rgb_source)
    model = instantiate_policy(cfg)
    rgb_encoder = getattr(model.obs_encoder, "rgb_encoder", None)
    if rgb_encoder is None:
        return model
    if rgb_source is not None:
        rgb_encoder.initialize_weights(rgb_source)
    elif rgb_encoder.tune_mode in {"freeze", "lora"}:
        raise ValueError(
            "Fresh RGB training with tune_mode=freeze or lora would freeze a random backbone; "
            "set initialization.rgb to pretrained weights or "
            "agent.rgb_backbone_config.tune_mode=full to train from scratch"
        )
    return model


def load_encoder_prior(cfg, encoder, fields) -> dict[str, dict[str, torch.Tensor]]:
    source = cfg.initialization.encoder
    payload = torch.load(Path(source).expanduser(), map_location="cpu", weights_only=True)
    encoder.load_state_dict(payload["encoder_state"], strict=True)
    state = payload["normalizer_state"]
    affines = {}
    with open_dict(cfg.normalization):
        for key in fields:
            mode = payload["normalization"][key]
            cfg.normalization[key] = mode
            if mode != "identity":
                affines[key] = {name: state[f"fields.{key}.{name}"] for name in ("scale", "offset")}
    return affines


def configure_normalizer(model, cfg, dataset, field_dims):
    if dataset.episode_store[dataset.action_key].shape[-1] != model.control_action_dim:
        raise ValueError("Dataset primary action width must match policy control output")
    model.configure_normalizer(field_dims, cfg.normalization)


def initialize_policy(model, cfg, dataset, field_dims, *,
                      hand_affine=None, encode_hand=None, inherited_affines=None):
    configure_normalizer(model, cfg, dataset, field_dims)
    fit_observation_normalizer(dataset, model.normalizer, cfg.normalization, inherited_affines=inherited_affines)
    fit_action_normalizer(
        dataset, model.normalizer, hand_affine=hand_affine, encode_hand=encode_hand, center_rotvec=model.center_rotvec,
    )
    return model
