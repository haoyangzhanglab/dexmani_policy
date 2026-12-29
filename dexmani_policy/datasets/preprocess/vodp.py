"""Cache single-frame VGGT features for VO-DP."""

from typing import Any, cast

import hydra
import numpy as np
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf

from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.variants.vodp import feature_layout
from dexmani_policy.datasets.zarr_io import check_chunks, open_features, write_features
from dexmani_policy.models.obs.rgb.vodp import VODPFeatureExtractor


@hydra.main(version_base=None, config_path="../../configs", config_name="vodp")
@torch.inference_mode()
def main(cfg: DictConfig) -> None:
    config = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))
    store = EpisodeStore(config["zarr_path"], keys=("rgb",))
    store.validate_task(config["task_name"])

    rgb = config["policy"]["encoder"]["rgb"]
    output, shape, metadata = feature_layout(store, rgb)
    if output.exists():
        open_features(output, shape, metadata)
        print(f"Using existing VO-DP features at {output}")
        return

    check_chunks(store.data["rgb"], store.path)
    device = torch.device(config["training"]["device"])
    extractor = VODPFeatureExtractor(rgb, device)

    def extract(frames: NDArray[np.uint8]) -> torch.Tensor:
        batch = torch.from_numpy(frames).permute(0, 3, 1, 2).to(device)
        return torch.stack(extractor(batch), dim=1)

    write_features(output, shape, metadata, store, extract)
    print(f"Saved VO-DP features to {output}")


if __name__ == "__main__":
    main()
