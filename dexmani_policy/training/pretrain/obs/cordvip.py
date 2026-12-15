"""Train, export and load the CordViP observation encoder."""

import argparse
from pathlib import Path

import torch
from hydra.utils import instantiate

from dexmani_policy.common.io import load_checkpoint, module_state, save_checkpoint
from dexmani_policy.datasets.loader import WindowDataLoader
from dexmani_policy.models.obs.intermediate.cordvip import CordViPPretrainModel
from dexmani_policy.training.initialization import initialize_policy, normalizer_states, validate_pretraining_sources
from dexmani_policy.training.setup import prepare_training
from dexmani_policy.training.trainer import Trainer


def export_encoder(checkpoint: dict, output_path: str | Path) -> None:
    cfg = checkpoint["effective_config"]
    state = checkpoint["model_state"]
    processing = cfg["data_processing"] or {}
    save_checkpoint(output_path, {
        "encoder_state": {key: value.cpu() for key, value in module_state(state, "encoder").items()},
        "normalizer_state": {key: value.cpu() for key, value in module_state(state, "normalizer").items()},
        "normalization": cfg["normalization"],
        "data_processing": {key: processing[key] for key in cfg["shape_meta"] if key in processing},
        "task_name": cfg["task_name"],
        "train_episode_ids": cfg["training_data"]["train_episode_ids"],
    })


class CordViPTrainer(Trainer):
    """Validate by epoch and keep only the latest pretraining checkpoint."""

    def save(self, *, final):
        saved = self.checkpoint()
        save_checkpoint(self.output_dir / "checkpoints/latest.pt", saved)
        if final:
            export_encoder(saved, self.output_dir / "encoder.pt")
            print(f"Saved encoder.pt and checkpoints/latest.pt at step {self.global_step}")


def train_cordvip(cfg, *, checkpoint=None):
    dataset = instantiate(cfg["dataset"], zarr_path=cfg["zarr_path"], _convert_="all")
    loader = prepare_training(cfg, dataset, resume=checkpoint is not None)

    model = CordViPPretrainModel(
        dataset.shape_meta, cfg["normalization"], n_obs_steps=dataset.n_obs_steps, **cfg["model"],
    )
    if checkpoint is None:
        dataset.fit_normalizer(model.normalizer)
    else:
        model.load_state_dict(checkpoint["model_state"], assign=True)
        model.normalizer.validate()
    model.to(device=cfg["training"]["device"], dtype=torch.float32)

    names, parameters = zip(*model.named_parameters())
    optimizer = torch.optim.AdamW([{"params": parameters, "param_names": list(names)}], **cfg["optimizer"])

    val_loader = None
    validation = dataset.get_validation_dataset()
    if validation is not None:
        val_loader = WindowDataLoader(
            validation, seed=cfg["training"]["seed"], batch_size=cfg["dataloader"]["batch_size"], shuffle=False,
        )
    CordViPTrainer(cfg, model, loader, optimizer, checkpoint=checkpoint, val_loader=val_loader).train()


def initialize_cordvip(cfg, dataset):
    source = cfg["initialization"]["encoder"]
    if source is None:
        return initialize_policy(cfg, dataset)
    prior = load_checkpoint(source)
    validate_pretraining_sources(dataset, "CordViP encoder", prior["task_name"], set(prior["train_episode_ids"]))
    processing = cfg["data_processing"] or {}
    # Keep the coordinate system in which the encoder was trained.
    for key in dataset.sensor_modalities:
        if prior["data_processing"].get(key) != processing.get(key):
            raise ValueError(f"CordViP encoder and policy dataset differ in {key} preprocessing")
        cfg["normalization"][key] = prior["normalization"][key]
    inherited = normalizer_states(prior["normalizer_state"], dataset.sensor_modalities)
    model = initialize_policy(cfg, dataset, inherited=inherited)
    model.obs_encoder.load_state_dict(prior["encoder_state"])
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export a pretrained CordViP observation encoder")
    parser.add_argument("--export-encoder", nargs=2, required=True, metavar=("CHECKPOINT", "OUTPUT"))
    checkpoint, output = parser.parse_args(argv).export_encoder
    export_encoder(load_checkpoint(checkpoint), output)


if __name__ == "__main__":
    main()
