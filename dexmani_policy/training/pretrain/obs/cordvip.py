"""Train, export and load the CordViP observation encoder."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from dexmani_policy.common.io import load_checkpoint, module_state, save_checkpoint
from dexmani_policy.datasets.demonstrations import CordViPPretrainDataset
from dexmani_policy.models.obs.correspondence.cordvip import CordViPPretrainModel
from dexmani_policy.training.data import bind_training_data, minimum_frames
from dexmani_policy.training.initialization import initialize_policy, weights_sha256
from dexmani_policy.training.trainer import train_steps, training_precision

if TYPE_CHECKING:
    from dexmani_policy.datasets.demonstrations import DemonstrationDataset


def export_encoder(model: CordViPPretrainModel, cfg: dict[str, Any]) -> None:
    windows = cfg["training_windows"]
    save_checkpoint(
        Path(cfg["output_dir"]) / "encoder.pt",
        {
            "encoder_state": {key: value.cpu() for key, value in model.encoder.state_dict().items()},
            "normalizer_state": {key: value.cpu() for key, value in model.normalizer.state_dict().items()},
            "normalization": cfg["normalization"],
            "data_processing": cfg["data_processing"] or {},
            "task_name": cfg["task_name"],
            "episodes": windows["episodes"],
            "annotations": windows.get("annotations", {}),
        },
    )


def train_cordvip(cfg: dict[str, Any], *, checkpoint: dict[str, Any] | None = None) -> None:
    dataset = CordViPPretrainDataset(
        cfg["zarr_path"],
        cfg["dataset"],
        min_frames=minimum_frames(cfg),
        contact=cfg["model"]["contact_loss_weight"] > 0,
    )
    bind_training_data(cfg, dataset, resume=checkpoint is not None)
    training = cfg["training"]

    with training_precision(training):
        model = CordViPPretrainModel(
            dataset.shape_meta, cfg["normalization"], n_obs_steps=dataset.n_obs_steps, **cfg["model"]
        )
        if checkpoint is None:
            dataset.fit_normalizer(model.normalizer)
        else:
            model.load_state_dict(checkpoint["model_state"], assign=True)
            model.normalizer.validate()
        model.to(device=training["device"], dtype=torch.float32)

        names, parameters = zip(*model.named_parameters())
        optimizer = torch.optim.AdamW([{"params": parameters, "param_names": list(names)}], **cfg["optimizer"])

        step = train_steps(cfg, dataset, model, optimizer, checkpoint=checkpoint)
        if step == training["total_steps"]:
            export_encoder(model, cfg)


def initialize_cordvip(cfg: dict[str, Any], dataset: DemonstrationDataset) -> torch.nn.Module:
    source = cfg["initialization"]["encoder"]
    if source is None:
        return initialize_policy(cfg, dataset)
    prior = load_checkpoint(source)
    episodes = prior["episodes"]
    dataset.check_sources(prior["task_name"], (row[0] for row in episodes), episodes=episodes)
    if prior["annotations"] != cfg["training_windows"].get("annotations", {}):
        raise ValueError("CordViP object annotations changed. Use the same Zarr for both stages.")
    processing = cfg["data_processing"] or {}
    inherited = {}
    for key in dataset.sensor_modalities:
        if prior["data_processing"].get(key) != processing.get(key):
            raise ValueError(f"CordViP encoder and policy dataset differ in {key} preprocessing")
        cfg["normalization"][key] = prior["normalization"][key]
        inherited[key] = module_state(prior["normalizer_state"], key)
    cfg["pretraining_sha256"] = weights_sha256(prior["encoder_state"], prior["normalizer_state"])
    model = initialize_policy(cfg, dataset, inherited=inherited)
    model.obs_encoder.load_state_dict(prior["encoder_state"])
    return model
