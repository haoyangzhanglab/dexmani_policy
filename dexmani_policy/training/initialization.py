from pathlib import Path

import hydra
import torch
from omegaconf import open_dict

from dexmani_policy.common.normalizer import normalization_feature_shapes
from dexmani_policy.training.data import (
    fit_action_normalizer,
    fit_observation_normalizer,
)


def resolve_rgb_architecture(agent, source):
    name = agent.get("rgb_backbone_name")
    if name not in ("dino", "siglip"):
        return
    rgb = dict(agent.get("rgb_backbone_config") or {})
    if rgb.get("architecture") is not None:
        return
    if source is None:
        raise ValueError("Fresh HF RGB requires initialization.rgb or an explicit architecture")
    from transformers import AutoConfig, SiglipVisionConfig

    config_class = SiglipVisionConfig if name == "siglip" else AutoConfig
    rgb["architecture"] = config_class.from_pretrained(source).to_dict()
    with open_dict(agent):
        agent.rgb_backbone_config = rgb


def inherit_rgb_architecture(agent, saved_agent):
    name = agent.get("rgb_backbone_name")
    saved_name = saved_agent.get("rgb_backbone_name")
    if name != saved_name:
        raise ValueError(f"RGB backbone differs from initialization policy: current={name!r}, checkpoint={saved_name!r}")
    if name not in ("dino", "dinov3", "siglip"):
        return
    rgb = dict(agent.get("rgb_backbone_config") or {})
    if rgb.get("architecture") is not None:
        return
    rgb["architecture"] = saved_agent["rgb_backbone_config"]["architecture"]
    with open_dict(agent):
        agent.rgb_backbone_config = rgb


def create_policy(cfg):
    model = hydra.utils.instantiate(cfg.agent, _convert_="all")
    rgb_encoder = getattr(model.obs_encoder, "rgb_encoder", None)
    if rgb_encoder is None:
        return model
    rgb_source = cfg.initialization.get("rgb")
    if rgb_source is not None:
        rgb_encoder.initialize_weights(rgb_source)
    elif getattr(rgb_encoder, "tune_mode", None) in {"freeze", "lora"}:
        raise ValueError(
            "Fresh RGB training with tune_mode=freeze or lora would freeze a random backbone; "
            "set initialization.rgb to pretrained weights or "
            "agent.rgb_backbone_config.tune_mode=full to train from scratch"
        )
    return model


def load_encoder_prior(cfg, encoder, fields):
    source = cfg.initialization.encoder
    payload = torch.load(Path(source).expanduser(), map_location="cpu", weights_only=True)
    encoder.load_state_dict(payload["encoder_state"], strict=True)
    with open_dict(cfg.normalization):
        for key in fields:
            cfg.normalization[key] = payload["normalization"][key]
    inherited_fields = tuple(key for key in fields if cfg.normalization[key] != "identity")
    return payload["normalizer_state"], inherited_fields


def configure_normalizer(model, cfg, dataset, field_dims):
    if dataset.episode_store[dataset.action_key].shape[-1] != model.control_action_dim:
        raise ValueError("Dataset primary action width must match policy control output")
    feature_shapes = normalization_feature_shapes(
        field_dims, cfg.normalization, required_identity_fields=model.required_identity_fields,
        required_limits_fields=model.required_limits_fields,
    )
    model.configure_normalizer(field_dims, feature_shapes)


def initialize_policy(model, cfg, dataset, field_dims, *,
                      hand_affine=None, encode_hand=None, pretrained_state=None, inherited_fields=()):
    configure_normalizer(model, cfg, dataset, field_dims)
    fit_observation_normalizer(
        dataset, model.normalizer, cfg.normalization,
        initial_state=pretrained_state, inherited_fields=inherited_fields,
    )
    fit_action_normalizer(
        dataset, model.normalizer, hand_affine=hand_affine, encode_hand=encode_hand, center_rotvec=model.center_rotvec,
    )
    return model
