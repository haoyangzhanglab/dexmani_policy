"""Track initial scene queries in RGB-D demonstrations for 3D Flow Diffusion Policy."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch
import zarr
from tqdm import tqdm

from dexmani_policy.common.camera import project_points_to_grid
from dexmani_policy.common.io import atomic_path
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.variant.scene_flow import cached_flow, flow_path, initial_queries


@torch.inference_mode()
def track_clips(tracker, rgb, pixels, device):
    """Yield consecutive tracks with one shared endpoint for computing displacements."""
    video = torch.as_tensor(rgb, device=device).movedim(-1, 1)
    pixels = pixels.to(device)
    tracks = pixels.new_empty((len(rgb), len(pixels), 2))
    visible = torch.empty(tracks.shape[:2], device=device, dtype=torch.bool)
    tracks[0], visible[0] = pixels, True
    columns = torch.arange(len(pixels), device=device)
    anchors = torch.nn.functional.pad(pixels, (1, 0))
    size = pixels.new_tensor([rgb.shape[2], rgb.shape[1]])
    stride = 16
    frames = torch.arange(stride, device=device)[:, None]
    end = 1
    while end < len(rgb):
        if end == 1:
            stop = min(2 * stride, len(rgb))
            clip, queries = video[:stop], anchors
        else:
            stop = min(end + stride, len(rgb))
            history = torch.linspace(0, end - 1, stride, device=device).round().long()
            clip = torch.cat((video[history], video[end:stop]))
            last = torch.where(visible[history], frames, 0).amax(0)
            recent = torch.cat((last[:, None], tracks[history[last], columns]), dim=1)
            queries = torch.cat((anchors, recent))

        xy, mask = tracker(clip[None].float(), queries=queries[None])
        # Re-estimate both endpoints of the first displacement in the same clip.
        length = stop - end + 1
        xy, mask = xy[0, -length:], mask[0, -length:]
        mask = mask & ((xy >= -0.5) & (xy < size - 0.5)).all(-1)
        if end > 1:
            # A recent track must meet the initial track while both are visible
            # and stay within two pixels of it. Never splice tracks within a clip.
            initial, recent = xy.chunk(2, dim=1)
            fixed, local = mask.chunk(2, dim=1)
            local = local & (torch.linalg.vector_norm(initial - recent, dim=-1) <= 2)
            use_local = (fixed & local).any(0) & (
                (local[1:] & local[:-1]).sum(0) > (fixed[1:] & fixed[:-1]).sum(0)
            )
            xy = torch.where(use_local[:, None], recent, initial)
            mask = torch.where(use_local, local, fixed)
        tracks[end:stop], visible[end:stop] = xy[1:], mask[1:]
        yield slice(end - 1, stop), xy.cpu().numpy(), mask.cpu().numpy()
        end = stop


def lift_flow(pixels, visible, depth, intrinsics, extrinsics):
    """Unproject OpenCV pixel centers with millimeter depth, then take q[t] - q[t-1] in meters."""
    # track_clips already excludes off-image tracks. Keep invalid coordinates out of indexing.
    pixels = np.where(visible[..., None], pixels, 0)
    u, v = np.rint(pixels).astype(np.int64).transpose(2, 0, 1)
    z = depth[np.arange(len(depth))[:, None], v, u] * np.float32(1e-3)
    observed = visible & (z > 0)
    rays = np.concatenate((pixels, np.ones_like(z[..., None])), axis=-1)
    camera = (rays @ np.linalg.inv(intrinsics).transpose(0, 2, 1)) * z[..., None]
    xyz = (camera - extrinsics[:, None, :, 3]) @ extrinsics[:, :, :3]
    valid = observed[1:] & observed[:-1]
    flow = np.diff(xyz, axis=0)
    flow[~valid] = 0
    return flow, valid


def label_episode(store, episode, queries, tracker, device):
    start, end = store.episode_starts[episode], store.episode_ends[episode]
    rgb = store.data["rgb"][start:end]
    depth = store.data["depth"][start:end]
    intrinsics = store.read_chunk("camera_intrinsic", start, end).reshape(-1, 3, 3)
    extrinsics = store.read_chunk("camera_extrinsic", start, end).reshape(-1, 3, 4)
    height, width = depth.shape[1:]
    grid, inside = project_points_to_grid(
        torch.from_numpy(queries)[None], torch.from_numpy(intrinsics[:1]),
        torch.from_numpy(extrinsics[:1]), (height, width),
    )
    if not inside.all():
        raise ValueError(f"Episode {episode} has initial query points outside the calibrated camera")
    pixels = (grid[0] + 1) * torch.tensor([width / 2, height / 2]) - 0.5
    flow = np.zeros((len(rgb), len(queries), 3), np.float32)
    valid = np.zeros(flow.shape[:2], bool)
    for frames, tracks, visible in track_clips(tracker, rgb, pixels, device):
        rows = slice(frames.start + 1, frames.stop)
        flow[rows], valid[rows] = lift_flow(tracks, visible, depth[frames], intrinsics[frames], extrinsics[frames])
    return flow, valid


def pack_scene_flow(dataset, output: str | Path | None = None) -> Path:
    """Export a standalone training Zarr with the original episode IDs and frame offsets."""
    store = dataset.episode_store
    source = Path(store.path)
    output = source.parent / "fdp3" / source.name if output is None else Path(output).expanduser()
    if not dataset.episode_mask.all():
        raise ValueError("Pack all episodes before selecting the training split")
    if output.exists():
        raise FileExistsError(output)
    queries, flow, valid = dataset.load_labels()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / source.name
        group = zarr.open_group(temporary, mode="w")
        group.attrs.update(store.attrs)
        zarr.copy(store.meta, group)
        group.create_dataset("meta/query_points", data=queries, chunks=(1, dataset.num_queries, 3))
        data = group.create_group("data")
        for key, values in (("scene_flow", flow), ("flow_valid", valid)):
            data.create_dataset(key, data=values, chunks=(256, *values.shape[1:]))
        for key, shape in store.frame_shapes.items():
            name = store.data[key].basename
            array = data.create_dataset(name, shape=(len(flow), *shape), chunks=(16, *shape), dtype="f4")
            for start in range(0, len(array), 512):
                stop = min(start + 512, len(array))
                array[start:stop] = store.read_chunk(key, start, stop)
        temporary.rename(output)
    return output


def main(argv=None):
    from dexmani_policy.train import build_dataset, load_config

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pack", action="store_true", help="Pack all labeled episodes into fdp3/<task>.zarr")
    mode.add_argument("--force", action="store_true", help="Re-track the selected episodes after RGB-D edits")
    parser.add_argument("--output", type=Path, help="Destination Zarr for --pack")
    parser.add_argument("overrides", nargs="*", help="Same Hydra overrides as training with --config-name=fdp3")
    args = parser.parse_intermixed_args(argv)
    if args.output is not None and not args.pack:
        parser.error("--output requires --pack")
    cfg = load_config("fdp3", args.overrides)
    if args.pack:
        dataset = build_dataset(cfg)
        dataset.episode_store.validate_task(cfg.task_name)
        print(f"Saved {pack_scene_flow(dataset, args.output)}")
        return
    store = EpisodeStore(
        cfg.zarr_path, keys=("point_cloud", "rgb", "depth", "camera_intrinsic", "camera_extrinsic"),
        pc_dim=3, point_cloud_key=cfg.dataset.get("point_cloud_key", "point_cloud"),
    )
    store.validate_task(cfg.task_name)
    if store.data["depth"].dtype != np.uint16 or store.frame_shapes["depth"] != store.frame_shapes["rgb"][:2]:
        raise ValueError("3D FDP requires aligned RGB and uint16 depth in millimeters")
    train, val, _ = store.split(
        seed=cfg.dataset.seed, val_episodes=cfg.dataset.val_episodes, max_train_episodes=cfg.dataset.max_train_episodes,
    )
    episodes = np.flatnonzero(train | val)
    anchors = initial_queries(store, episodes, cfg.policy.num_queries)
    device = cfg.training.device
    tracker = None
    for episode, queries in zip(tqdm(episodes, desc="3D flow"), anchors):
        path = flow_path(store, episode, len(queries))
        episode_id = store.episode_ids[episode]
        if not args.force and cached_flow(path, episode_id, store.episode_lengths[episode], queries) is not None:
            continue
        if tracker is None:
            tracker = torch.hub.load("facebookresearch/co-tracker:main", "cotracker3_offline", trust_repo=True)
            tracker.to(device).eval()
        flow, valid = label_episode(store, episode, queries, tracker, device)
        with atomic_path(path) as temporary, temporary.open("wb") as file:
            np.savez(file, episode_id=episode_id, query_points=queries, scene_flow=flow, flow_valid=valid)


if __name__ == "__main__":
    main()
