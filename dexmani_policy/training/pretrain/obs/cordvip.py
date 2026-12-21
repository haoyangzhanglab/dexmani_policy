"""Train, export and load the CordViP observation encoder."""

from pathlib import Path

import torch

from dexmani_policy.common.io import load_checkpoint, module_state, save_checkpoint
from dexmani_policy.datasets.demonstrations import CordViPPretrainDataset
from dexmani_policy.models.obs.intermediate.cordvip import CordViPPretrainModel
from dexmani_policy.training.initialization import initialize_policy, weights_sha256
from dexmani_policy.training.trainer import train_steps, training_precision


def export_encoder(checkpoint: dict, output_path: str | Path) -> None:
    cfg = checkpoint["effective_config"]
    state = checkpoint["model_state"]
    windows = cfg["training_windows"]
    save_checkpoint(output_path, {
        "encoder_state": {key: value.cpu() for key, value in module_state(state, "encoder").items()},
        "normalizer_state": {key: value.cpu() for key, value in module_state(state, "normalizer").items()},
        "normalization": cfg["normalization"],
        "data_processing": cfg["data_processing"] or {},
        "task_name": cfg["task_name"],
        "episodes": windows["episodes"],
        "annotations": windows.get("annotations", {}),
    })


def train_cordvip(cfg, *, checkpoint=None):
    dataset = CordViPPretrainDataset(cfg)
    dataset.prepare_training(cfg, resume=checkpoint is not None)
    training = cfg["training"]

    with training_precision(training):
        model = CordViPPretrainModel(
            dataset.shape_meta, cfg["normalization"], n_obs_steps=dataset.n_obs_steps, **cfg["model"],
        )
        if checkpoint is None:
            dataset.fit_normalizer(model.normalizer)
        else:
            model.load_state_dict(checkpoint["model_state"], assign=True)
            model.normalizer.validate()
        model.to(device=training["device"], dtype=torch.float32)

        names, parameters = zip(*model.named_parameters())
        optimizer = torch.optim.AdamW([{"params": parameters, "param_names": list(names)}], **cfg["optimizer"])

        saved = train_steps(cfg, dataset, model, optimizer, checkpoint=checkpoint)
        if saved["global_step"] == training["total_steps"]:
            export_encoder(saved, Path(cfg["output_dir"]) / "encoder.pt")


def initialize_cordvip(cfg, dataset):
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
