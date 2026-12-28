"""Publish complete Zarr stores and read cached visual features."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import zarr
from numpy.typing import NDArray
from torch import Tensor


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


def read_features(features: zarr.Array, rows: NDArray[np.int64]) -> Tensor:
    """Decompress each one-frame chunk directly into its slot in the batch."""
    batch = np.empty((len(rows), *features.shape[1:]), dtype=features.dtype)
    for row, out in zip(rows, batch):
        features.get_basic_selection(row, out=out)
    return torch.from_numpy(batch)
