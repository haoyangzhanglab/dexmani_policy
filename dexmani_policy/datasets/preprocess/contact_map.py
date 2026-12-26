"""Compute per-point contact scores and write a self-contained CordViP Zarr."""

import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import zarr
from numpy.typing import NDArray
from tqdm import trange

from dexmani_policy.common.observations import CORDVIP_FIELDS
from dexmani_policy.datasets.episodes import EpisodeStore

CHUNK_ROWS = 16
NORMAL_NEIGHBORS = 30
CPU_PAIRS_PER_TILE = 1 << 17  # 3 MiB of FP64 XYZ offsets.


def estimate_open3d_normals(points: NDArray[np.float32]) -> NDArray[np.float64]:
    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=NORMAL_NEIGHBORS))
    return np.asarray(cloud.normals)


def estimate_batch_normals(points: torch.Tensor) -> torch.Tensor:
    """Estimate normals by local PCA. The contact score ignores their signs."""
    from pytorch3d.ops import estimate_pointcloud_normals

    return estimate_pointcloud_normals(
        points,
        neighborhood_size=NORMAL_NEIGHBORS,
        disambiguate_directions=False,
        use_symeig_workaround=False,  # Use torch.linalg.eigh for nearly planar neighborhoods.
    )


def contact_from_distances(projection: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
    """Reduce normal-weighted distances over the hand, reusing the projection workspace."""
    cosine = projection.abs_().div_(distance + 1e-8)
    minimum = (1 - cosine).exp_().mul_(distance).amin(dim=-1)
    return (2 * torch.sigmoid(-10 * minimum)).float()


def compute_contact_scores(points: torch.Tensor, normals: torch.Tensor, hand: torch.Tensor) -> torch.Tensor:
    """Score each object point by its minimum normal-weighted distance to the hand.

    Inputs are FP64 XYZ coordinates and normals in [frames, points, 3] order.
    The hand and object can have different point counts.
    """
    delta = hand[:, None, :, :] - points[:, :, None, :]
    projection = (delta * normals[:, :, None, :]).sum(dim=-1)
    distance = torch.linalg.vector_norm(delta, dim=-1)
    return contact_from_distances(projection, distance)


def tiled_contact_scores(points: torch.Tensor, normals: torch.Tensor, hand: torch.Tensor) -> torch.Tensor:
    """Bound CPU pairwise storage while comparing each object point with the entire hand."""
    # Contiguous coordinate planes let CPU kernels vectorize across hand points.
    points, normals, hand = (x.transpose(1, 2).contiguous() for x in (points, normals, hand))
    tile = max(1, CPU_PAIRS_PER_TILE // (hand.shape[0] * hand.shape[2]))
    scores = []
    for objects, directions in zip(points.split(tile, dim=2), normals.split(tile, dim=2)):
        dx, dy, dz = (hand[:, :, None] - objects[..., None]).unbind(dim=1)
        nx, ny, nz = directions[..., None].unbind(dim=1)
        projection = (dx * nx).addcmul_(dy, ny).addcmul_(dz, nz)
        distance = dx.square_().addcmul_(dy, dy).addcmul_(dz, dz).sqrt_()
        scores.append(contact_from_distances(projection, distance))
    return torch.cat(scores, dim=1)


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
    buffer = EpisodeStore(source, keys=CORDVIP_FIELDS, pc_dim=3)
    device = torch.device(device)
    # Fuse the pairwise computation and reduction without storing a dense distance matrix.
    score = torch.compile(compute_contact_scores, fullgraph=True) if device.type == "cuda" else tiled_contact_scores
    rows = int(buffer.episode_offsets[-1])
    shapes = {**buffer.frame_shapes, "contact_map": buffer.frame_shapes["object_pointcloud"][:1]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".contact-", dir=output.parent) as directory:
        temporary = Path(directory) / "data.zarr"
        group = zarr.open_group(temporary, mode="w")
        group.attrs.update(buffer.attrs, fields=list(shapes))
        zarr.copy(buffer.meta, group)
        data = group.create_group("data")
        outputs = {
            key: data.create_dataset(key, shape=(rows, *shape), chunks=(CHUNK_ROWS, *shape), dtype="float32")
            for key, shape in shapes.items()
        }
        # Spawn Open3D workers to avoid inheriting the parent's OpenMP runtime.
        workers = (
            nullcontext()
            if pytorch3d_normals or num_workers == 1
            else ProcessPoolExecutor(
                max_workers=num_workers,
                mp_context=get_context("spawn"),
                initializer=torch.set_num_threads,
                initargs=(1,),
            )
        )
        with workers as pool:
            map_normals = pool.map if pool else map
            for start in trange(0, rows, CHUNK_ROWS, desc="Contact maps", mininterval=5):
                stop = min(start + CHUNK_ROWS, rows)
                batch = {key: buffer.read_chunk(key, start, stop) for key in CORDVIP_FIELDS}
                objects = torch.as_tensor(batch["object_pointcloud"], device=device)
                if pytorch3d_normals:
                    normals = estimate_batch_normals(objects)
                else:
                    estimates = map_normals(estimate_open3d_normals, batch["object_pointcloud"])
                    normals = torch.as_tensor(np.stack(list(estimates)), device=device)
                hand = torch.as_tensor(batch["hand_pointcloud"], dtype=torch.float64, device=device)
                batch["contact_map"] = score(objects.double(), normals.double(), hand).cpu().numpy()
                for key, values in batch.items():
                    outputs[key][start:stop] = values
        temporary.rename(output)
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
