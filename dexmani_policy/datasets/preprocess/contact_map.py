"""Build a self-contained CordViP Zarr with offline contact labels."""

import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import zarr

from dexmani_policy.common.config import positive_int
from dexmani_policy.datasets.episode_store import EpisodeStore

CHUNK_ROWS = 16


def estimate_normals(points):
    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30))
    return np.asarray(cloud.normals)


def point_contacts(points, normals, hand):
    """Map each object's minimum normal-weighted distance to a contact score."""
    dx, dy, dz = (hand[:, :, None] - points[..., None]).unbind(dim=1)
    nx, ny, nz = normals[..., None].unbind(dim=1)
    projection = (dx * nx).addcmul_(dy, ny).addcmul_(dz, nz)
    distance = dx.square_().addcmul_(dy, dy).addcmul_(dz, dz).sqrt_()
    cosine = projection.abs_().div_(distance + 1e-8)
    minimum = (1 - cosine).exp_().mul_(distance).amin(dim=-1)
    decay = (-10 * minimum).exp()
    return 2 * decay / (1 + decay)


def batched_contact_maps(object_points, object_normals, hand_points, device):
    import torch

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
        contacts[:, columns] = point_contacts(objects[:, :, columns], normals[:, :, columns], hand)
    return contacts.cpu().numpy()


def generate(zarr_path, output=None, num_workers=1, *, device="cpu"):
    import torch

    positive_int(num_workers, "num_workers")
    source = Path(zarr_path).expanduser().absolute()
    output = source.parent / "cordvip" / source.name if output is None else Path(output).expanduser()
    if output.exists():
        raise FileExistsError(f"Contact output already exists: {output}")
    fields = ("hand_pointcloud", "object_pointcloud", "joint_state")
    buffer = EpisodeStore(source, keys=fields, pc_dim=3)
    rows = int(buffer.episode_ends[-1])
    point_count = buffer["object_pointcloud"].shape[1]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".contact-", dir=output.parent) as directory:
        temporary = Path(directory) / "data.zarr"
        group = zarr.open_group(zarr.DirectoryStore(temporary), mode="w")
        group.attrs.update(buffer.attrs)
        zarr.copy(buffer.meta, group)
        data = group.create_group("data")
        outputs = {}
        for key, shape in buffer.frame_shapes.items():
            outputs[key] = data.create_dataset(
                key, shape=(rows, *shape), chunks=(CHUNK_ROWS, *shape), dtype="float32",
            )
        labels = data.create_dataset(
            "contact_map", shape=(rows, point_count),
            chunks=(CHUNK_ROWS, point_count), dtype="float32",
        )
        # Open3D's OpenMP runtime cannot safely be inherited by forked workers.
        pool = ProcessPoolExecutor(
            max_workers=num_workers, mp_context=get_context("spawn"),
            initializer=torch.set_num_threads, initargs=(1,),
        ) if num_workers > 1 else None
        with pool or nullcontext():
            for start in range(0, rows, CHUNK_ROWS):
                stop = min(start + CHUNK_ROWS, rows)
                batch = {key: buffer.read_chunk(key, start, stop) for key in fields}
                for key, values in batch.items():
                    outputs[key][start:stop] = values
                objects, hand = batch["object_pointcloud"], batch["hand_pointcloud"]
                normals = pool.map(estimate_normals, objects) if pool else map(estimate_normals, objects)
                labels[start:stop] = batched_contact_maps(objects, np.stack(list(normals)), hand, device)
                print(f"Contact rows {stop}/{rows}", flush=True)
        temporary.rename(output)
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--zarr-path", required=True)
    parser.add_argument("--output", help="Defaults to cordvip/<input name> alongside the input Zarr")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device", help="Point-pair computation device, e.g. cuda:0")
    generate(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
