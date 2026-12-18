"""Train a policy, action representation or observation encoder with a Hydra recipe."""

from pathlib import Path

import hydra
from hydra.core.config_store import ConfigStore
from hydra.utils import get_method
from omegaconf import OmegaConf

from dexmani_policy.models.obs.rgb.presets import VISION_PRESETS

for name, preset in VISION_PRESETS.items():
    ConfigStore.instance().store(group="vision", name=name, node=preset, package="_global_")


@hydra.main(version_base=None, config_path="configs")
def main(cfg):
    from dexmani_policy.common.runtime import set_seed

    train = get_method(cfg._target_)
    cfg = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    directory = Path(cfg["workspace"]["output_dir"]).expanduser().resolve()
    for name in ("config.yaml", "metrics.jsonl", "encoder.pt", "codebook.npz"):
        if (directory / name).exists():
            raise FileExistsError(f"Training output already exists: {directory / name}")
    cfg["workspace"]["output_dir"] = str(directory)
    set_seed(cfg["training"]["seed"])
    train(cfg)


if __name__ == "__main__":
    main()
