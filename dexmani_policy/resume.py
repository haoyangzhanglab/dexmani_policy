"""Continue policy or encoder training from the run's latest checkpoint."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from dexmani_policy.common.io import load_checkpoint


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--max-updates", type=int, help="Limit additional updates without changing the LR schedule")
    parser.add_argument("--device")
    parser.add_argument("--zarr-path", help="New location of the same dataset")
    parser.add_argument("--num-workers", type=int)
    args = parser.parse_args(argv)

    directory = args.run.expanduser().resolve()
    checkpoint = load_checkpoint(directory / "checkpoints/latest.pt")
    cfg = checkpoint["effective_config"]
    step = checkpoint["global_step"]
    if step >= cfg["training"]["total_steps"]:
        print(f"Training already complete at step {step}")
        return

    from hydra.utils import get_method

    cfg["output_dir"] = str(directory)
    if args.device is not None:
        cfg["training"]["device"] = args.device
    if args.zarr_path is not None:
        cfg["zarr_path"] = args.zarr_path
    if args.num_workers is not None:
        cfg["dataloader"]["num_workers"] = args.num_workers
    if args.max_updates is not None:
        cfg["max_updates"] = args.max_updates

    get_method(cfg["_target_"])(cfg, checkpoint=checkpoint)


if __name__ == "__main__":
    main()
