"""Start a new policy run on one device with optional weight initialization."""

import hydra
from omegaconf import open_dict

from dexmani_policy.training.config import CONFIG_ROOT
from dexmani_policy.training.trainer import build_trainer


@hydra.main(version_base=None, config_path=str(CONFIG_ROOT))
def main(cfg):
    with open_dict(cfg):
        max_updates = cfg.pop("max_updates", None)
    build_trainer(cfg).train(max_updates=max_updates)


if __name__ == "__main__":
    main()
