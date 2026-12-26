"""Train a policy, action representation or observation encoder with a Hydra recipe."""

from pathlib import Path
from typing import Any, cast

import hydra
from hydra.utils import get_method
from omegaconf import DictConfig, OmegaConf


@hydra.main(version_base=None, config_path="configs")
def main(cfg: DictConfig) -> None:
    from dexmani_policy.common.runtime import set_seed

    config = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))
    directory = Path(config["output_dir"]).expanduser().resolve()
    for name in ("config.yaml", "metrics.jsonl", "encoder.pt", "codebook.npz"):
        path = directory / name
        if path.exists():
            raise FileExistsError(f"Training output already exists: {path}")
    config["output_dir"] = str(directory)
    train = get_method(config["_target_"])
    set_seed(config["training"]["seed"])
    train(config)


if __name__ == "__main__":
    main()
