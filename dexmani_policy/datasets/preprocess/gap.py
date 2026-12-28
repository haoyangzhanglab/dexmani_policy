"""Extract frozen DINOv3 and temporal Pi3 tokens for the selected GAP demonstrations."""

from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import cv2
import hydra
import numpy as np
import torch
import zarr
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from dexmani_policy.datasets.variants.gap import GAPDataset
from dexmani_policy.models.obs.gap import GAPFeatureExtractor, patch_grids


def extract_episode(
    extractor: GAPFeatureExtractor, images: NDArray[np.uint8], data: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor]:
    def rgb_tensor(frames: NDArray[np.uint8]) -> torch.Tensor:
        rgb = torch.from_numpy(frames).permute(0, 3, 1, 2).to(extractor.pixel_max.device)
        return rgb.contiguous().float() / extractor.pixel_max

    rgb = rgb_tensor(images)
    resized = rgb_tensor(np.stack([cv2.resize(frame, extractor.pi3_size[::-1]) for frame in images]))
    history_span, interval = data["observation_chunk"], data["interval"]

    # BF16 rounding depends on batch shape. Cache only full batches of per-frame Pi3 encodings.
    max_views = min(len(images), history_span // interval + 1)
    cached_frames = len(images) // max_views * max_views
    cached_pi3 = torch.cat([extractor.encode_pi3(group) for group in resized[:cached_frames].split(max_views)])

    dinov3, pi3 = [], []
    for t in range(len(images)):
        # Include frame t in every history. Spread early views over the available frames.
        history = (
            slice(t - history_span, t + 1, interval)
            if t >= history_span
            else np.linspace(0, t, min(t + 1, max_views), dtype=int)
        )
        if max_views <= t + 1 <= cached_frames:
            hidden = cached_pi3[history]
        else:
            hidden = extractor.encode_pi3(resized[history])

        # DINOv3 sees only the current frame. Pi3 fuses the selected views for this frame.
        dinov3.append(extractor.encode_dinov3(rgb[t : t + 1]))
        pi3.append(extractor.decode_pi3(hidden, len(hidden)))
    return torch.cat(dinov3).cpu(), torch.cat(pi3).cpu()


@hydra.main(version_base=None, config_path="../../configs", config_name="gap")
@torch.inference_mode()
def main(cfg: DictConfig) -> None:
    config = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))
    dataset = GAPDataset(config)
    store = dataset.episode_store
    output = dataset.feature_path
    if output.exists():
        dataset.open_features()
        print(f"Using existing GAP features at {output}")
        return

    data = config["dataset"]
    history_span, interval = data["observation_chunk"], data["interval"]
    if history_span < 0 or interval <= 0 or history_span % interval:
        raise ValueError("GAP observation_chunk must be a nonnegative multiple of interval")

    encoder = config["policy"]["encoder"]
    rgb = encoder["rgb"]
    extractor = GAPFeatureExtractor(rgb, torch.device(config["training"]["device"]))
    output.parent.mkdir(parents=True, exist_ok=True)

    # Publish only complete features. One chunk per frame keeps shuffled reads local.
    with TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / "features.zarr"
        group = zarr.open_group(path, mode="w")
        group.attrs.update(dataset.feature_metadata)
        keys = ("dinov3_features", "pi3_features")
        for key, grid in zip(keys, patch_grids(rgb["image_size"]), strict=True):
            shape = (prod(grid), encoder["feature_dim"])
            group.create_dataset(
                key,
                shape=(int(dataset.lengths.sum()), *shape),
                chunks=(1, *shape),
                dtype=np.float32,
                compressor=zarr.Blosc(cname="zstd", clevel=3, shuffle=zarr.Blosc.BITSHUFFLE),
            )

        episodes = zip(dataset.starts, dataset.lengths, dataset.packed_starts, strict=True)
        for start, length, offset in tqdm(episodes, total=len(dataset.starts), desc="GAP episodes"):
            images = store.read_chunk("rgb", start, start + length)
            for key, tokens in zip(keys, extract_episode(extractor, images, data), strict=True):
                values = tokens.numpy()
                if not np.isfinite(values).all():
                    raise ValueError(f"Non-finite {key} at episode starting at frame {start}")
                group[key][offset : offset + length] = values

        path.rename(output)
    print(f"Saved GAP features to {output}")


if __name__ == "__main__":
    main()
