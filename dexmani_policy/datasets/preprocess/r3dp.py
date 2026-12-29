"""Cache one FP16 VGGT patch pyramid per demonstration frame for both R3DP stages."""

from typing import Any, cast

import hydra
import numpy as np
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf

from dexmani_policy.common.observations import observation_tensors
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.variants.r3dp import feature_layout
from dexmani_policy.datasets.zarr_io import open_features, write_features
from dexmani_policy.models.obs.rgb.r3dp import VGGTTeacher


@hydra.main(version_base=None, config_path="../../configs", config_name="pretrain/r3dp")
@torch.inference_mode()
def main(cfg: DictConfig) -> None:
    config = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))
    store = EpisodeStore(config["zarr_path"], keys=("rgb",))
    store.validate_task(config["task_name"])
    rgb = config["policy"]["encoder"]["rgb"]
    output, shape, metadata = feature_layout(store, rgb)
    if output.exists():
        open_features(output, shape, metadata)
        print(f"Using existing R3DP features at {output}")
        return

    device = torch.device(config["training"]["device"])
    teacher = VGGTTeacher(rgb, device)

    def extract(frames: NDArray[np.uint8]) -> torch.Tensor:
        batch = observation_tensors({"rgb": frames[:, None]}, rgb)
        return teacher(batch["rgb"][:, 0].to(device))

    write_features(output, shape, metadata, store, extract)
    print(f"Saved R3DP features to {output}")


if __name__ == "__main__":
    main()
