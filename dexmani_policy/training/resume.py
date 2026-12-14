"""Continue policy or encoder training from the run's latest checkpoint."""

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from dexmani_policy.common.config import positive_int


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--total-steps", type=int, help="New total optimizer steps, including completed steps")
    parser.add_argument("--device")
    parser.add_argument("--zarr-path", help="New location of the same dataset")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args(argv)

    from dexmani_policy.common.checkpoint import load_checkpoint

    directory = args.run.expanduser().resolve()
    checkpoint = load_checkpoint(directory / "checkpoints/latest.pt")
    cfg = OmegaConf.create(checkpoint["effective_config"])
    cfg.workspace.output_dir = str(directory)
    cfg.workspace.wandb_enabled = args.wandb
    if args.device is not None:
        cfg.training.device = args.device
    if args.zarr_path is not None:
        cfg.zarr_path = args.zarr_path
    if args.num_workers is not None:
        cfg.dataloader.num_workers = args.num_workers
    if args.total_steps is not None:
        cfg.training.loop.total_train_steps = positive_int(args.total_steps, "total_steps")
    if checkpoint["global_step"] >= cfg.training.loop.total_train_steps:
        print(f"Training already complete at step {checkpoint['global_step']}")
        return

    if "agent" in cfg:
        from dexmani_policy.training.trainer import build_trainer

        trainer = build_trainer(cfg, checkpoint=checkpoint)
    else:
        from dexmani_policy.training.pretrain.obs.cordvip import build_cordvip_trainer

        trainer = build_cordvip_trainer(cfg, checkpoint=checkpoint)
    del checkpoint
    trainer.train()


if __name__ == "__main__":
    main()
