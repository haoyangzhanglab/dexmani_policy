"""Export replay frames, depth, camera calibration and point clouds."""

from collections.abc import Iterator, Sequence
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any

import imageio.v3 as iio
import numpy as np
from numpy.typing import NDArray

from dexmani_policy.evaluation import CAMERA_MODALITIES
from dexmani_policy.evaluation.recording import open_video

DepthBuffers = dict[str, tuple[NDArray[Any], NDArray[np.bool_]]]


def camera_views(sim: bool, task: str, cameras: Sequence[str]) -> tuple[str, ...]:
    views: tuple[str, ...]
    if sim:
        views = ("single_view_camera",)
    elif task.startswith("bimanual_"):
        views = ("back", "handcam_rgb_left", "handcam_rgb_right")
    else:
        views = ("front", "left", "right", "handcam_rgb")
    if tuple(cameras) == ("all",):
        return views
    if not cameras or not set(cameras).issubset(views):
        raise ValueError(f"Available cameras for {task}: {list(views)}")
    return tuple(dict.fromkeys(cameras))


def read_camera(env: Any, camera: str, sim: bool, fields: frozenset[str], far: float | None) -> dict[str, NDArray[Any]]:
    """Render only the requested views and channels, retaining native depth units."""
    if sim:
        env.scene.update_render()
        data = env.camera.get_data(fields)
        if "depth" in fields:
            data["valid_mask"] = data["depth"] > 0
        if "point_cloud" in fields:
            data["point_cloud"] = data["point_cloud"].cpu().numpy()
        return data

    from dexjoco import policy_env

    cam_id = env.model.camera(camera).id
    data = {"camera_extrinsic": policy_env.camera_extrinsic(env.data, cam_id, origin=np.zeros(3))}
    if "camera_intrinsic" in fields or "point_cloud" in fields:
        data["camera_intrinsic"] = policy_env.camera_intrinsic(
            env.render_height, env.render_width, env.model.cam_fovy[cam_id]
        )
    env.renderer.update_scene(env.data, camera=camera)
    if fields & {"rgb", "point_cloud"}:
        data["rgb"] = env.renderer.render()
    if fields.isdisjoint({"depth", "point_cloud"}):
        return data

    env.renderer.enable_depth_rendering()
    try:
        depth = env.renderer.render()
    finally:
        env.renderer.disable_depth_rendering()
    data["depth"] = depth
    data["valid_mask"] = policy_env.valid_depth(depth, far)
    if "point_cloud" in fields:
        n = np.count_nonzero(data["valid_mask"])
        data["point_cloud"] = (
            policy_env.depth_to_point_cloud(
                data["rgb"],
                depth,
                intrinsic=data["camera_intrinsic"],
                position=env.data.cam_xpos[cam_id],
                rotation=env.data.cam_xmat[cam_id].reshape(3, 3),
                far=far,
                num_points=n,
            )
            if n
            else np.empty((0, 6), dtype=np.float32)
        )
    return data


def save_points(directory: Path, points: NDArray[Any], index: int, timestamp: float) -> None:
    if index == 0:
        directory.mkdir(parents=True)
    np.savez_compressed(directory / f"{index:06d}.npz", points=points, frame_index=index, timestamp=timestamp)


def depth_limits(env: Any, sim: bool, modalities: set[str]) -> dict[str, float]:
    if sim and "depth" in modalities:
        return {"near_m": env.camera.camera.near, "far_m": env.camera.camera.far}
    if not sim and modalities & {"depth", "point_cloud"}:
        clipping = env.model.vis.map
        extent = env.model.stat.extent
        return {"near_m": clipping.znear * extent, "far_m": clipping.zfar * extent}
    return {}


def depth_buffers(
    directory: Path, views: Sequence[str], shape: tuple[int, ...], dtype: type[np.uint16] | type[np.float32]
) -> DepthBuffers:
    # At stride=1 the sampled depths and masks can exceed RAM.
    (directory / "depth").mkdir()

    def allocate(pixel_type: type[np.generic]) -> NDArray[Any]:
        with TemporaryFile(dir=directory) as stream:
            return np.memmap(stream, mode="w+", dtype=pixel_type, shape=shape)

    return {name: (allocate(dtype), allocate(np.bool_)) for name in views}


def save_depths(
    directory: Path, buffers: DepthBuffers, limits: dict[str, float], keyframes: list[int], dt: float
) -> None:
    count = len(keyframes)
    timestamps = np.asarray(keyframes) * dt
    for name, (values, masks) in buffers.items():
        np.savez_compressed(
            directory / "depth" / f"{name}.npz",
            **limits,
            depth=values[:count],
            valid_mask=masks[:count],
            frame_indices=keyframes,
            timestamps=timestamps,
        )


def export_frames(
    directory: Path,
    env: Any,
    steps: Iterator[dict[str, Any] | None],
    *,
    num_actions: int,
    sim: bool,
    dt: float,
    fps: float | None,
    width: int,
    height: int,
    views: Sequence[str],
    modalities: set[str],
    stride: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Stream the video at every step. Save sensor arrays at the chosen stride and final step."""
    keyframes: list[int] = []
    keyframe_fields = frozenset(modalities.intersection(CAMERA_MODALITIES) | {"camera_extrinsic"})
    video_fields = frozenset({"rgb", "camera_extrinsic"})
    calibration: dict[str, dict[str, Any]] = {name: {"extrinsics": []} for name in views}
    frames = {"keyframe_indices": keyframes, "modalities": sorted(modalities), "dt": dt, "timestamp_unit": "s"}
    if views:
        # Extrinsics follow video frames when RGB is exported and keyframes otherwise.
        frames.update(
            width=width,
            height=height,
            calibration=calibration,
            camera_intrinsic="OpenCV K, integer pixel centers",
            camera_extrinsic="world to OpenCV camera [R|t], m",
        )
    if modalities & {"point_cloud", "model_point_cloud"}:
        frames["point_cloud"] = {"frame": "world", "xyz_unit": "m", "rgb_range": [0, 1]}

    limits = depth_limits(env, sim, modalities)
    depths = {}
    if "depth" in modalities:
        frames["depth_unit"] = "mm" if sim else "m"
        max_keyframes = (num_actions + stride - 1) // stride + 1
        shape = (max_keyframes, height, width)
        depths = depth_buffers(directory, views, shape, np.uint16 if sim else np.float32)
    with ExitStack() as resources:
        writers = {}
        if "rgb" in modalities:
            assert fps is not None
            frames["fps"] = fps
            for name in views:
                (directory / "rgb" / name).mkdir(parents=True)
                video = open_video(directory / "videos" / f"{name}.mp4", fps, width, height)
                writers[name] = resources.enter_context(video)

        for index, outcome in enumerate(steps):
            timestamp = index * dt
            keyframe = index % stride == 0 or outcome is not None
            if keyframe:
                keyframes.append(index)
                if "model_point_cloud" in modalities:
                    clouds = env.get_observation(("hand_pointcloud", "object_pointcloud"))
                    for role in ("hand", "object"):
                        path = directory / "model_point_cloud" / role
                        save_points(path, clouds[f"{role}_pointcloud"], index, timestamp)
            elif not writers:
                continue
            fields = keyframe_fields if keyframe else video_fields
            if index == 0:
                fields = fields | {"camera_intrinsic"}
            for name in views:
                data = read_camera(env, name, sim, fields, limits.get("far_m"))
                camera_calibration = calibration[name]
                if index == 0:
                    if any(data[key].shape[:2] != (height, width) for key in fields & {"rgb", "depth"}):
                        raise ValueError(f"{name} images do not match the requested calibration size")
                    camera_calibration["intrinsics"] = data["camera_intrinsic"].reshape(3, 3).tolist()
                camera_calibration["extrinsics"].append(data["camera_extrinsic"].reshape(3, 4).tolist())
                if writers:
                    writers[name].write_frame(data["rgb"])
                    if keyframe:
                        iio.imwrite(directory / "rgb" / name / f"{index:06d}.png", data["rgb"])
                if "depth" in fields:
                    values, masks = depths[name]
                    row = len(keyframes) - 1
                    np.copyto(values[row], data["depth"], casting="no")
                    masks[row] = data["valid_mask"]
                if "point_cloud" in fields:
                    save_points(directory / "point_cloud" / name, data["point_cloud"], index, timestamp)

    if depths:
        save_depths(directory, depths, limits, keyframes, dt)
    assert outcome is not None
    frames["frame_count"] = index + 1
    return frames, outcome
