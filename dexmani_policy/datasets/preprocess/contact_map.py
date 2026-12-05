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
from dexmani_policy.datasets.episode_store import EpisodeStore, check_finite

CHUNK_ROWS = 16
FRAME_BATCH = 4
POINT_TILE = 256


def estimate_normals(points):
    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30))
    return np.asarray(cloud.normals)


def batched_contact_maps(object_points, object_normals, hand_points, device):
    import torch

    objects, normals, hand = (
        torch.as_tensor(values, dtype=torch.float64, device=device)
        for values in (object_points, object_normals, hand_points)
    )
    contacts = torch.empty(objects.shape[:2], dtype=torch.float32, device=device)
    # Bound the dense pairwise tensors independently of the point counts.
    for frame_start in range(0, len(objects), FRAME_BATCH):
        batch = slice(frame_start, frame_start + FRAME_BATCH)
        hand_tiles = hand[batch].split(POINT_TILE, dim=1)
        for start in range(0, objects.shape[1], POINT_TILE):
            columns = slice(start, start + POINT_TILE)
            points = objects[batch, columns]
            nx, ny, nz = normals[batch, columns, None].unbind(dim=-1)
            minimum = points.new_full(points.shape[:2], torch.inf)
            for hand_tile in hand_tiles:
                dx, dy, dz = (hand_tile[:, None] - points[:, :, None]).unbind(dim=-1)
                distance = dx.square().addcmul_(dy, dy).addcmul_(dz, dz).sqrt_()
                projection = (dx * nx).addcmul_(dy, ny).addcmul_(dz, nz)
                projection.abs_().div_(distance + 1e-8)
                score = (1 - projection).exp_().mul_(distance)
                minimum = torch.minimum(minimum, score.amin(dim=-1))
            decay = (-10 * minimum).exp()
            contacts[batch, columns] = 2 * decay / (1 + decay)
    return contacts.cpu().numpy()


def generate(zarr_path, output=None, num_workers=1, *, device="cpu"):
    import torch

    positive_int(num_workers, "num_workers")
    device = torch.device(device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Contact generation supports device=cpu or cuda")
    source = Path(zarr_path).expanduser().absolute()
    output = source.parent / "cordvip" / source.name if output is None else Path(output).expanduser()
    if output.exists():
        raise FileExistsError(f"Contact output already exists: {output}")
    fields = {"hand_pointcloud": slice(0, 3), "object_pointcloud": slice(0, 3), "joint_state": None}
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
        for key, columns in fields.items():
            array = buffer[key]
            shape = (*array.shape[:-1], 3) if columns is not None else array.shape
            outputs[key] = data.create_dataset(
                key, shape=shape, chunks=(CHUNK_ROWS, *shape[1:]), dtype="float32",
            )
        labels = data.create_dataset(
            "contact_map", shape=(rows, point_count),
            chunks=(CHUNK_ROWS, point_count), dtype="float32",
        )
        # Open3D's OpenMP runtime cannot safely be inherited by forked workers.
        workers = (
            ProcessPoolExecutor(
                max_workers=num_workers, mp_context=get_context("spawn"),
                initializer=torch.set_num_threads, initargs=(1,),
            )
            if num_workers > 1 else nullcontext()
        )
        with workers as pool:
            map_frames = map if pool is None else pool.map
            for start in range(0, rows, CHUNK_ROWS):
                stop = min(start + CHUNK_ROWS, rows)
                points = {}
                for key, columns in fields.items():
                    values = buffer.read(key, slice(start, stop), columns=columns)
                    if columns is not None:
                        check_finite(buffer, key, start, values, columns)
                        points[key] = values
                    outputs[key][start:stop] = values
                objects, hand = points["object_pointcloud"], points["hand_pointcloud"]
                normals = np.stack(list(map_frames(estimate_normals, objects)))
                labels[start:stop] = batched_contact_maps(objects, normals, hand, device)
                print(f"Contact rows {stop}/{rows}", flush=True)
        temporary.rename(output)
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zarr-path", required=True)
    parser.add_argument("--output", help="Defaults to cordvip/<input name> alongside the input Zarr")
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--device", default="cpu", help="Point-pair computation device, e.g. cuda:0")
    args = parser.parse_args()
    generate(args.zarr_path, args.output, args.num_workers, device=args.device)


if __name__ == "__main__":
    main()
