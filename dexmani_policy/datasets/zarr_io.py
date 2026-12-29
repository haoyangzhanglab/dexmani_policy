"""Publish complete Zarr stores and read cached visual features."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch
import zarr
from numpy.typing import NDArray
from torch import Tensor
from tqdm import tqdm

from dexmani_policy.datasets.episodes import EpisodeStore


@contextmanager
def atomic_zarr(output: Path) -> Iterator[zarr.Group]:
    """Keep partial datasets invisible to training if preprocessing fails."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / "data.zarr"
        yield zarr.open_group(path, mode="w")
        path.rename(output)


def check_chunks(array: zarr.Array, root: str | Path) -> None:
    # Zarr silently substitutes the fill value for a missing frame.
    count = array.nchunks_initialized
    if count != array.nchunks:
        raise ValueError(f"Incomplete {root}/{array.path}: {count}/{array.nchunks} chunks")


def write_features(
    path: Path,
    shape: tuple[int, ...],
    metadata: dict[str, Any],
    store: EpisodeStore,
    extract: Callable[[NDArray[np.uint8]], Tensor],
) -> None:
    """Extract RGB features in batches and store one FP16 chunk per frame for random access."""
    batch_size = min(store.data["rgb"].chunks[0], 16)
    with atomic_zarr(path) as group:
        group.attrs.update(metadata)
        features = group.create_dataset(
            "features",
            shape=shape,
            chunks=(1, *shape[1:]),
            dtype=np.float16,
            fill_value=np.nan,
            compressor=zarr.Blosc(cname="lz4", clevel=1, shuffle=zarr.Blosc.SHUFFLE),
        )
        for start in tqdm(range(0, shape[0], batch_size), desc=path.parent.name):
            stop = min(start + batch_size, shape[0])
            frames = store.read_chunk("rgb", start, stop)
            tokens = extract(frames).half().cpu().numpy()
            # Finite FP32 features can overflow when cast to FP16.
            if not np.isfinite(tokens).all():
                raise ValueError(f"Non-finite features for {path} at frames [{start}, {stop})")
            features[start:stop] = tokens


def open_features(path: Path, shape: tuple[int, ...], metadata: dict[str, Any]) -> zarr.Array:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run python -m dexmani_policy.datasets.preprocess.{path.parent.name} first."
        )
    group = zarr.open_group(path, mode="r")
    features = group["features"]
    if group.attrs.asdict() != metadata or features.shape != shape or features.dtype != np.float16:
        raise ValueError(f"Features do not match the demonstrations or extraction settings: {path}")
    check_chunks(features, path)
    return features


def read_features(features: zarr.Array, rows: NDArray[np.int64]) -> Tensor:
    """Decompress each one-frame chunk directly into its slot in the batch."""
    batch = np.empty((len(rows), *features.shape[1:]), dtype=features.dtype)
    for row, out in zip(rows, batch):
        features.get_basic_selection(row, out=out)
    return torch.from_numpy(batch)
