"""Start a new policy training run on one device."""

import hydra
from omegaconf import open_dict

from dexmani_policy.training.config import CONFIG_ROOT


@hydra.main(version_base=None, config_path=str(CONFIG_ROOT))
def main(cfg):
    from dexmani_policy.training.trainer import build_trainer

    with open_dict(cfg):
        max_updates = cfg.pop("max_updates", None)
    build_trainer(cfg).train(max_updates=max_updates)


if __name__ == "__main__":
    main()
