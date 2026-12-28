"""Cache single-frame VGGT features for VO-DP."""

from typing import Any, cast

import hydra
import numpy as np
import torch
import zarr
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.variants.vodp import feature_layout, open_features
from dexmani_policy.datasets.zarr_io import atomic_zarr, check_chunks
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

    images = store.data["rgb"]
    check_chunks(images, store.path)

    device = torch.device(config["training"]["device"])
    extractor = VODPFeatureExtractor(rgb, device)

    with atomic_zarr(output) as group:
        group.attrs.update(metadata)
        features = group.create_dataset(
            "features",
            shape=shape,
            chunks=(1, *shape[1:]),
            dtype=np.float16,
            fill_value=np.nan,
            compressor=zarr.Blosc(cname="lz4", clevel=1, shuffle=zarr.Blosc.SHUFFLE),
        )

        batch_size = min(images.chunks[0], 16)
        for start in tqdm(range(0, len(images), batch_size), desc="VO-DP features"):
            stop = min(start + batch_size, len(images))
            frames = store.read_chunk("rgb", start, stop)
            batch = torch.from_numpy(frames).permute(0, 3, 1, 2).to(device)

            # Check after the FP16 cast, which can overflow even for finite FP32 features.
            tokens = torch.stack(extractor(batch), dim=1).half().cpu().numpy()
            if not np.isfinite(tokens).all():
                raise ValueError(f"Non-finite VO-DP features at frames [{start}, {stop})")
            features[start:stop] = tokens

    print(f"Saved VO-DP features to {output}")


if __name__ == "__main__":
    main()
