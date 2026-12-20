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

from dexmani_policy.datasets.episodes import EpisodeStore

CHUNK_ROWS = 16


def estimate_normals(points: np.ndarray) -> np.ndarray:
    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30))
    return np.asarray(cloud.normals)


def compute_contact_scores(points: torch.Tensor, normals: torch.Tensor, hand: torch.Tensor) -> torch.Tensor:
    """Score each object point by its minimum normal-weighted distance to the hand."""
    dx, dy, dz = (hand[:, :, None] - points[..., None]).unbind(dim=1)
    nx, ny, nz = normals[..., None].unbind(dim=1)
    projection = (dx * nx).addcmul_(dy, ny).addcmul_(dz, nz)
    distance = dx.square_().addcmul_(dy, dy).addcmul_(dz, dz).sqrt_()
    cosine = projection.abs_().div_(distance + 1e-8)
    minimum = (1 - cosine).exp_().mul_(distance).amin(dim=-1)
    decay = (-10 * minimum).exp()
    return 2 * decay / (1 + decay)


def compute_contact_maps(
    object_points: np.ndarray, object_normals: np.ndarray, hand_points: np.ndarray, device: str | torch.device,
) -> np.ndarray:
    """Compute [frames, object points] labels in the original point order."""
    objects, normals, hand = (
        torch.as_tensor(values, dtype=torch.float64, device=device).transpose(1, 2).contiguous()
        for values in (object_points, object_normals, hand_points)
    )
    frames, _, count = objects.shape
    contacts = objects.new_empty((frames, count), dtype=torch.float32)
    # Compare each object point with the whole hand, bounding the pairwise workspace.
    max_pairs = 1024**2 if hand.is_cuda else 512**2
    tile = max(1, max_pairs // (frames * hand.shape[-1]))
    for start in range(0, count, tile):
        columns = slice(start, start + tile)
        contacts[:, columns] = compute_contact_scores(objects[:, :, columns], normals[:, :, columns], hand)
    return contacts.cpu().numpy()


def generate_contact_labels(zarr_path, output=None, num_workers=1, *, device="cpu"):
    source = Path(zarr_path).expanduser().absolute()
    output = source.parent / "cordvip" / source.name if output is None else Path(output).expanduser()
    if output.exists():
        raise FileExistsError(f"Contact output already exists: {output}")
    fields = ("hand_pointcloud", "object_pointcloud", "joint_state")
    buffer = EpisodeStore(source, keys=fields, pc_dim=3)
    rows = int(buffer.episode_ends[-1])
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
        # Open3D's OpenMP runtime cannot safely be inherited by forked workers.
        pool = None if num_workers == 1 else ProcessPoolExecutor(
            max_workers=num_workers, mp_context=get_context("spawn"),
            initializer=torch.set_num_threads, initargs=(1,),
        )
        with pool or nullcontext():
            for start in range(0, rows, CHUNK_ROWS):
                stop = min(start + CHUNK_ROWS, rows)
                batch = {key: buffer.read_chunk(key, start, stop) for key in fields}
                objects = batch["object_pointcloud"]
                normals = pool.map(estimate_normals, objects) if pool else map(estimate_normals, objects)
                batch["contact_map"] = compute_contact_maps(
                    objects, np.stack(list(normals)), batch["hand_pointcloud"], device,
                )
                for key, values in batch.items():
                    outputs[key][start:stop] = values
                print(f"Contact rows {stop}/{rows}", flush=True)
        temporary.rename(output)
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--zarr-path", required=True)
    parser.add_argument("--output", help="Defaults to cordvip/<input name> alongside the input Zarr")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device", help="Point-pair computation device, e.g. cuda:0")
    generate_contact_labels(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
