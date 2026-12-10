import argparse
from contextlib import contextmanager
from math import isfinite
from pathlib import Path
from typing import Any, cast

import hydra
import torch
from omegaconf import OmegaConf, open_dict
from torch.utils.data import DataLoader

from dexmani_policy.common.checkpoint import (
    Checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from dexmani_policy.common.config import positive_int
from dexmani_policy.common.io_util import atomic_path, cleanup_on_exit
from dexmani_policy.common.pytorch_util import (
    dict_apply,
    get_rng_state,
    set_rng_state,
    set_seed,
)
from dexmani_policy.training.config import check_fresh_output, load_config
from dexmani_policy.training.data import (
    build_train_loader,
    close_data_loader,
    epoch_batch_groups,
    fit_observation_normalizer,
    record_data_processing,
    record_training_data,
)
from dexmani_policy.training.logging import (
    ExperimentLogger,
    accumulate_metrics,
    to_log_scalars,
)
from dexmani_policy.training.optimization import (
    backward_microbatches,
    build_scheduler,
    clip_gradients,
    restore_optimizer,
)
from dexmani_policy.training.runtime import lock_run_directory, training_signals


@contextmanager
def open_run(method, argv=None):
    parser = argparse.ArgumentParser(description=f"Pretrain the {method} observation encoder")
    parser.add_argument("--config", help="Config name or relative path under dexmani_policy/configs")
    parser.add_argument("--resume-from", metavar="RUN_DIR", help="Resume the run's checkpoints/latest.pt")
    parser.add_argument("--zarr-path", help="Relocate the same training dataset on resume")
    parser.add_argument("--device")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--log-interval", type=int)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("overrides", nargs="*", help="Fresh run overrides, e.g. zarr_path=... workspace.output_dir=...")
    args = parser.parse_intermixed_args(argv)
    resuming = args.resume_from is not None
    if resuming and (args.config is not None or args.overrides):
        parser.error("Resume uses the saved recipe. Use --zarr-path to relocate the dataset")
    if not resuming and args.zarr_path is not None:
        parser.error("For fresh runs use a zarr_path=... override")

    directory = args.resume_from
    if not resuming:
        cfg = load_config(args.config or f"pretrain/obs/{method}", args.overrides)
        directory = cfg.workspace.output_dir
    with lock_run_directory(directory, create=not resuming) as directory:
        checkpoint = None
        if resuming:
            checkpoint = load_checkpoint(directory / "checkpoints/latest.pt")
            cfg = OmegaConf.create(checkpoint.effective_config)
            if args.zarr_path is not None:
                cfg.zarr_path = args.zarr_path
        cfg.workspace.output_dir = str(directory)
        if args.no_wandb:
            with open_dict(cfg):
                cfg.workspace.wandb_enabled = False
        if args.device is not None:
            cfg.training.device = args.device
        if args.num_workers is not None:
            cfg.dataloader.num_workers = args.num_workers
        if args.log_interval is not None:
            cfg.training.loop.log_interval_steps = args.log_interval
        yield cfg, checkpoint, args.max_updates


def export_encoder(checkpoint, output_path):
    state = checkpoint.model_state
    payload: dict[str, Any] = {
        f"{name}_state": {
            key.removeprefix(f"{name}."): value.detach().cpu()
            for key, value in state.items() if key.startswith(f"{name}.")
        }
        for name in ("encoder", "normalizer")
    }
    if not payload["encoder_state"]:
        raise ValueError("Checkpoint has no encoder.* parameters")
    payload["normalization"] = checkpoint.effective_config["normalization"]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(output_path) as temporary:
        torch.save(payload, temporary)


@torch.no_grad()
def evaluate(model, dataset, batch_size, device, *, stop):
    if stop.requested:
        return None
    device = torch.device(device)
    rng_state, training = get_rng_state(device), model.training
    try:
        # Seed the validation device without resetting other GPUs.
        validation_seed = 0
        torch.set_rng_state(torch.Generator().manual_seed(validation_seed).get_state())
        if device.type == "cuda":
            torch.cuda.set_rng_state(torch.Generator(device=device).manual_seed(validation_seed).get_state(), device)
        model.eval()
        totals: dict[str, torch.Tensor | float] = {}
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        for batch in loader:
            if stop.requested:
                return None
            count = next(iter(batch["obs"].values())).shape[0]
            _, metrics = model(dict_apply(batch, lambda x: x.to(device)))
            accumulate_metrics(totals, metrics, weight=count)
        if stop.requested:
            return None
        metrics = to_log_scalars({f"val/{key}": value / len(dataset) for key, value in totals.items()})
        invalid = {key: value for key, value in metrics.items() if not isfinite(value)}
        if invalid:
            raise ValueError(f"Non-finite observation pretraining validation metrics: {invalid}")
        return metrics
    finally:
        model.train(training)
        set_rng_state(rng_state, device)


def train(cfg, build_model, *, checkpoint=None, max_updates=None, before_optimizer_step=None):
    resuming = checkpoint is not None
    step = checkpoint.global_step if resuming else 0
    if resuming and step >= cfg.training.loop.total_train_steps:
        export_encoder(checkpoint, Path(cfg.workspace.output_dir) / "encoder.pt")
        print(f"Exported completed encoder at step {step}")
        return
    device = torch.device(cfg.training.device)
    resume_rng_state = checkpoint.require_rng_state(device.type) if resuming else None
    if not resuming:
        check_fresh_output(cfg.workspace.output_dir, "encoder.pt")
    if max_updates is not None:
        positive_int(max_updates, "max_updates")
    log_interval = positive_int(cfg.training.loop.log_interval_steps, "training.loop.log_interval_steps")
    num_epochs = positive_int(cfg.training.num_epochs, "training.num_epochs")
    save_every = positive_int(cfg.training.save_every_epochs, "training.save_every_epochs")
    keep_epochs = cfg.training.get("keep_epoch_checkpoints", False)
    accumulation = positive_int(
        cfg.training.loop.gradient_accumulation_steps, "training.loop.gradient_accumulation_steps",
    )

    if not resuming:
        set_seed(cfg.training.seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    dataset = hydra.utils.instantiate(cfg.dataset, zarr_path=cfg.zarr_path, _convert_="all")
    record_training_data(cfg, dataset.episode_store, dataset.train_mask, dataset.val_mask)
    record_data_processing(cfg, dataset)
    if resuming and cfg.data_processing != checkpoint.effective_config["data_processing"]:
        raise ValueError("Dataset observation processing differs from the saved configuration")
    print(f"[Dataset] {dataset.training_summary()}")
    validation = dataset.get_validation_dataset()
    if validation is not None:
        positive_int(cfg.training.val_every_epochs, "training.val_every_epochs")
        print(f"[Dataset] val windows={len(validation):,}")
    loader = build_train_loader(cfg, dataset)
    batches_per_epoch = len(loader)
    model = build_model(dataset)
    updates_per_epoch = (batches_per_epoch + accumulation - 1) // accumulation
    if resuming:
        model.load_state_dict(checkpoint.model_state, strict=True)
        model.normalizer.validate()
    else:
        with open_dict(cfg.training.loop):
            cfg.training.loop.total_train_steps = num_epochs * updates_per_epoch
        if validation is not None:
            dataset.episode_store.validate_fields(dataset.consumed_fields, dataset.val_mask)
        fit_observation_normalizer(dataset, model.normalizer, cfg.normalization, fields=dataset.consumed_fields)
    model.to(device=device, dtype=torch.float32)
    names, parameters = zip(*((name, p) for name, p in model.named_parameters() if p.requires_grad))
    optimizer_options = dict(cfg.optimizer)
    if "betas" in optimizer_options:
        optimizer_options["betas"] = tuple(optimizer_options["betas"])
    optimizer = torch.optim.AdamW(
        [{"params": parameters, "param_names": list(names)}], **optimizer_options,
    )
    total = cfg.training.loop.total_train_steps
    if resuming:
        restore_optimizer(optimizer, checkpoint.optimizer_state)
    scheduler = build_scheduler(
        optimizer, cfg.training.lr_scheduler, cfg.training.lr_warmup_steps, total,
        lr_min_ratio=cfg.training.get("lr_min_ratio"),
        state=checkpoint.scheduler_state if resuming else None,
    )
    del checkpoint
    stop_step = total if max_updates is None else min(total, step + max_updates)

    def forward(batch, *, log_metrics):
        count = next(iter(batch["obs"].values())).shape[0]
        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
        loss, metrics = model(batch, log_metrics=log_metrics)
        return loss, metrics, count

    iterator = None
    logger = ExperimentLogger(cfg, resume_step=step if resuming else None)
    with cleanup_on_exit(logger.close), cleanup_on_exit(lambda: close_data_loader(loader, iterator)):
        print(f"[{type(model).__name__}] samples={len(dataset)}, batches_per_epoch={batches_per_epoch}, "
              f"batch={cfg.dataloader.batch_size}, accumulation={accumulation}, total_updates={total}")
        with training_signals() as stop:
            initial_step = step
            if resume_rng_state is not None:
                set_rng_state(resume_rng_state, device)
            while step < stop_step:
                model.train()
                current_epoch, groups = epoch_batch_groups(loader, step, updates_per_epoch, accumulation)
                iterator = iter(loader)
                for group_size in groups:
                    record = (
                        step == initial_step
                        or (step + 1) % log_interval == 0
                        or step + 1 == stop_step
                    )
                    optimizer.zero_grad(set_to_none=True)
                    finite_loss, group_metrics = backward_microbatches(
                        iterator, group_size, parameters, forward, device=device, log_metrics=record,
                    )
                    clip_gradients(parameters, finite_loss, step=step)
                    if before_optimizer_step is not None:
                        before_optimizer_step(model, current_epoch)
                    lr = optimizer.param_groups[0]["lr"]
                    optimizer.step()
                    scheduler.step()
                    step += 1
                    if record:
                        metrics = {f"train/{key}": value for key, value in group_metrics.items()}
                        metrics.update({"train/lr": lr, "train/epoch": current_epoch})
                        logger.log(to_log_scalars(metrics), step)
                    epoch = step // updates_per_epoch
                    epoch_end = step % updates_per_epoch == 0
                    if validation is not None and epoch_end and epoch % cfg.training.val_every_epochs == 0:
                        metrics = evaluate(model, validation, cfg.dataloader.batch_size, device, stop=stop)
                        if metrics is not None:
                            logger.log(metrics, step)
                    periodic = epoch_end and epoch % save_every == 0
                    should_stop = stop.requested or step >= stop_step
                    if periodic or should_stop:
                        saved = Checkpoint(
                            global_step=step,
                            model_state=model.state_dict(),
                            optimizer_state=optimizer.state_dict(),
                            scheduler_state=scheduler.state_dict(),
                            effective_config=cast(dict, OmegaConf.to_container(cfg, resolve=True)),
                            rng_state=get_rng_state(device),
                        )
                        numbered = keep_epochs and (periodic or step == total)
                        filename = f"epoch_{epoch:04d}.pt" if numbered else "latest.pt"
                        save_checkpoint(logger.output_dir / "checkpoints" / filename, saved, update_latest=numbered)
                    if should_stop:
                        break
                if should_stop:
                    break
            export_encoder(saved, logger.output_dir / "encoder.pt")
            print(f"[{type(model).__name__}] Saved encoder.pt and checkpoints/latest.pt "
                  f"at epoch={epoch}, step={step}/{total}")


def main():
    parser = argparse.ArgumentParser(description="Export an observation encoder from a resume checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    checkpoint = load_checkpoint(args.checkpoint)
    export_encoder(checkpoint, args.output)


if __name__ == "__main__":
    main()
