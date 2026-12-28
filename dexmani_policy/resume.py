"""Resume training or export a missing CordViP encoder from the final checkpoint."""

import argparse
from pathlib import Path

from hydra.utils import get_method

from dexmani_policy.common.io import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--max-updates", type=int, help="Limit additional updates without changing the LR schedule")
    parser.add_argument("--device")
    parser.add_argument("--zarr-path", help="New location of the same dataset")
    parser.add_argument("--num-workers", type=int)
    overrides = vars(parser.parse_args())

    directory = overrides.pop("run").expanduser().resolve()
    checkpoint = load_checkpoint(directory / "checkpoints/latest.pt")

    # Keep the original training settings available for export.
    cfg = checkpoint["effective_config"].copy()
    if "device" in overrides:
        cfg["training"] = dict(cfg["training"], device=overrides.pop("device"))
    if "num_workers" in overrides:
        cfg["dataloader"] = dict(cfg["dataloader"], num_workers=overrides.pop("num_workers"))
    cfg.update(overrides, output_dir=str(directory))
    get_method(cfg["_target_"])(cfg, checkpoint=checkpoint)


if __name__ == "__main__":
    main()
