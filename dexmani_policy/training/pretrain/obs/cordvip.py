"""Train, export and load the CordViP observation encoder."""

import argparse
from pathlib import Path

import torch
from hydra.utils import instantiate

from dexmani_policy.common.io import load_checkpoint, module_state, save_checkpoint
from dexmani_policy.datasets.loader import WindowDataLoader
from dexmani_policy.models.obs.intermediate.cordvip import CordViPPretrainModel
from dexmani_policy.training.initialization import bind_pretraining, initialize_policy
from dexmani_policy.training.setup import prepare_training
from dexmani_policy.training.trainer import Trainer, training_precision


def export_encoder(checkpoint: dict, output_path: str | Path) -> None:
    cfg = checkpoint["effective_config"]
    state = checkpoint["model_state"]
    windows = cfg["training_windows"]
    fit = {row[0] for row in windows["episodes"]}
    save_checkpoint(output_path, {
        "encoder_state": {key: value.cpu() for key, value in module_state(state, "encoder").items()},
        "normalizer_state": {key: value.cpu() for key, value in module_state(state, "normalizer").items()},
        "normalization": cfg["normalization"],
        "data_processing": cfg["data_processing"] or {},
        "task_name": cfg["task_name"],
        "episodes": windows["episodes"],
        "annotations": {uid: data for uid, data in windows.get("annotations", {}).items() if uid in fit},
    })


class CordViPTrainer(Trainer):
    """Validate by epoch and keep only the latest pretraining checkpoint."""

    def save(self):
        saved = self.checkpoint()
        save_checkpoint(self.output_dir / "checkpoints/latest.pt", saved)
        if self.global_step == self.config["training"]["total_steps"]:
            export_encoder(saved, self.output_dir / "encoder.pt")
            print(f"Saved encoder.pt and checkpoints/latest.pt at step {self.global_step}")


def train_cordvip(cfg, *, checkpoint=None):
    dataset = instantiate(cfg["dataset"], zarr_path=cfg["zarr_path"], _convert_="all")
    loader = prepare_training(cfg, dataset, resume=checkpoint is not None)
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

        val_loader = None
        validation = dataset.get_validation_dataset()
        if validation is not None:
            val_loader = WindowDataLoader(
                validation, seed=training["seed"], batch_size=cfg["dataloader"]["batch_size"], shuffle=False,
            )
        CordViPTrainer(cfg, model, optimizer, checkpoint=checkpoint).train(loader, val_loader=val_loader)


def initialize_cordvip(cfg, dataset):
    source = cfg["initialization"]["encoder"]
    if source is None:
        return initialize_policy(cfg, dataset)
    prior = load_checkpoint(source)
    episodes = prior["episodes"]
    fit = {row[0] for row in episodes}
    bind_pretraining(cfg, dataset, "cordvip", prior["task_name"], fit,
                     prior["encoder_state"] | prior["normalizer_state"], episodes=episodes)
    annotations = cfg["training_windows"].get("annotations", {})
    for uid in fit.intersection(dataset.sources["train_episode_ids"]):
        if prior["annotations"].get(uid) != annotations.get(uid):
            raise ValueError(f"CordViP object annotations changed for {uid}. Use the same Zarr for both stages.")
    processing = cfg["data_processing"] or {}
    inherited = {}
    for key in dataset.sensor_modalities:
        if prior["data_processing"].get(key) != processing.get(key):
            raise ValueError(f"CordViP encoder and policy dataset differ in {key} preprocessing")
        cfg["normalization"][key] = prior["normalization"][key]
        inherited[key] = module_state(prior["normalizer_state"], key)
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
