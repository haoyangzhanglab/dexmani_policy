"""Compute per-point contact scores and write a self-contained CordViP Zarr."""

import argparse
import math
import tempfile
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import zarr
from numpy.typing import NDArray
from torch import Tensor
from tqdm import trange

from dexmani_policy.common.observations import CORDVIP_FIELDS
from dexmani_policy.datasets.episodes import EpisodeStore

CHUNK_ROWS = 16
NORMAL_NEIGHBORS = 30


def estimate_open3d_normals(points: NDArray[np.float32]) -> NDArray[np.float64]:
    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=NORMAL_NEIGHBORS))
    return np.asarray(cloud.normals)


def estimate_batch_normals(points: Tensor) -> Tensor:
    """Estimate normals by local PCA. The contact score ignores their signs."""
    from pytorch3d.ops import estimate_pointcloud_normals

    return estimate_pointcloud_normals(
        points,
        neighborhood_size=NORMAL_NEIGHBORS,
        disambiguate_directions=False,
        use_symeig_workaround=False,  # Use torch.linalg.eigh for nearly planar neighborhoods.
    )


def compute_contact_scores(points: Tensor, normals: Tensor, hand: Tensor) -> Tensor:
    """Score each object point by its minimum normal-weighted distance to the hand.

    FP64 inputs form pairs of shape [frames, object points, hand points, 3].
    """
    delta = hand[:, None, :, :] - points[:, :, None, :]
    projection = (delta * normals[:, :, None, :]).sum(dim=-1)
    distance = torch.linalg.vector_norm(delta, dim=-1)

    # Penalize tangential offsets equally for either orientation of the surface normal.
    alignment = projection.abs() / (distance + 1e-8)
    min_distance = (distance * (1 - alignment).exp()).amin(dim=-1)
    return (2 * torch.sigmoid(-10 * min_distance)).float()


@cache
def compile_cpu_scores() -> Callable[
    [NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]], NDArray[np.float32]
]:
    """Load Numba only for CPU scoring and reuse the compiled kernel across datasets."""
    from numba import njit, prange

    @njit(parallel=True)
    def cpu_scores(
        points: NDArray[np.float64], normals: NDArray[np.float64], hand: NDArray[np.float64]
    ) -> NDArray[np.float32]:
        """Reduce over hand points without allocating the pairwise distance matrix."""
        frames, num_points, _ = points.shape
        scores = np.empty((frames, num_points), dtype=np.float32)

        for row in prange(frames * num_points):  # type: ignore[attr-defined]
            frame, index = row // num_points, row % num_points
            x, y, z = points[frame, index]
            nx, ny, nz = normals[frame, index]

            min_distance = math.inf
            for j in range(hand.shape[1]):
                dx = hand[frame, j, 0] - x
                dy = hand[frame, j, 1] - y
                dz = hand[frame, j, 2] - z

                distance = math.sqrt(dx * dx + dy * dy + dz * dz)
                projection = dx * nx + dy * ny + dz * nz
                alignment = abs(projection) / (distance + 1e-8)
                min_distance = min(min_distance, distance * math.exp(1 - alignment))

            scores[frame, index] = 2 / (1 + math.exp(10 * min_distance))
        return scores

    return cpu_scores


@contextmanager
def contact_arrays(store: EpisodeStore, output: Path, num_frames: int) -> Iterator[dict[str, zarr.Array]]:
    """Publish the Zarr only after all frames and their contact labels have been written."""
    shapes = {**store.frame_shapes, "contact_map": store.frame_shapes["object_pointcloud"][:1]}
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".contact-", dir=output.parent) as directory:
        temporary = Path(directory) / "data.zarr"
        group = zarr.open_group(temporary, mode="w")
        group.attrs.update(store.attrs, fields=list(shapes))
        zarr.copy(store.meta, group)

        fields = group.create_group("data")
        yield {
            key: fields.create_dataset(key, shape=(num_frames, *shape), chunks=(CHUNK_ROWS, *shape), dtype="float32")
            for key, shape in shapes.items()
        }
        temporary.rename(output)


def normal_workers(num_workers: int, *, pytorch3d_normals: bool) -> ProcessPoolExecutor | nullcontext[None]:
    if pytorch3d_normals or num_workers == 1:
        return nullcontext()

    # Spawn Open3D workers to avoid inheriting the parent's OpenMP runtime.
    return ProcessPoolExecutor(
        max_workers=num_workers, mp_context=get_context("spawn"), initializer=torch.set_num_threads, initargs=(1,)
    )


def generate_contact_labels(
    zarr_path: str | Path,
    output: str | Path | None = None,
    num_workers: int = 1,
    *,
    device: str | torch.device = "cpu",
    pytorch3d_normals: bool = False,
) -> None:
    source = Path(zarr_path).expanduser().absolute()
    output = source.parent / "cordvip" / source.name if output is None else Path(output).expanduser()
    if output.exists():
        raise FileExistsError(f"Contact output already exists: {output}")

    store = EpisodeStore(source, keys=CORDVIP_FIELDS)
    device = torch.device(device)
    if device.type == "cuda":
        # Fuse the pairwise computation and reduction without storing a dense distance matrix.
        gpu_scores = torch.compile(compute_contact_scores, fullgraph=True)
    else:
        cpu_scores = compile_cpu_scores()

    num_frames = int(store.episode_offsets[-1])
    with (
        contact_arrays(store, output, num_frames) as outputs,
        normal_workers(num_workers, pytorch3d_normals=pytorch3d_normals) as pool,
    ):
        map_normals = pool.map if pool else map
        for start in trange(0, num_frames, CHUNK_ROWS, desc="Contact maps", mininterval=5):
            stop = min(start + CHUNK_ROWS, num_frames)
            batch = {key: store.read_chunk(key, start, stop) for key in CORDVIP_FIELDS}

            object_points = torch.as_tensor(batch["object_pointcloud"], device=device)
            if pytorch3d_normals:
                normals = estimate_batch_normals(object_points)
            else:
                estimates = map_normals(estimate_open3d_normals, batch["object_pointcloud"])
                normals = torch.as_tensor(np.stack(list(estimates)), device=device)

            hand_points = torch.as_tensor(batch["hand_pointcloud"], dtype=torch.float64, device=device)
            if device.type == "cuda":
                batch["contact_map"] = gpu_scores(object_points.double(), normals.double(), hand_points).cpu().numpy()
            else:
                batch["contact_map"] = cpu_scores(
                    object_points.double().numpy(), normals.double().numpy(), hand_points.numpy()
                )

            for key, values in batch.items():
                outputs[key][start:stop] = values

    print(f"Saved {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--zarr-path", required=True)
    parser.add_argument("--output", help="Defaults to cordvip/<input name> alongside the input Zarr")
    normals = parser.add_mutually_exclusive_group()
    normals.add_argument("--num-workers", type=int, help="Open3D normal estimation workers (default: 1)")
    normals.add_argument("--pytorch3d-normals", action="store_true", help="Estimate normals in batches on --device")
    parser.add_argument("--device", help="Contact computation device, e.g. cuda:0 (default: cpu)")
    generate_contact_labels(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
