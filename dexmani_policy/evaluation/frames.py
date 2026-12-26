"""Export replay frames, depth, camera calibration and point clouds."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryFile
from typing import TYPE_CHECKING, Any

import imageio.v3 as iio
import numpy as np
from numpy.typing import NDArray

from dexmani_policy.evaluation import CAMERA_MODALITIES
from dexmani_policy.evaluation.recording import open_video

if TYPE_CHECKING:
    from dexmani_policy.evaluation.runners.dexjoco import DexJoCoReplay
    from dexmani_policy.evaluation.runners.dexmani_sim import DexManiSimReplay

DepthBuffers = dict[str, tuple[NDArray[Any], NDArray[np.bool_]]]


def camera_views(views: tuple[str, ...], task: str, cameras: Sequence[str]) -> tuple[str, ...]:
    if tuple(cameras) == ("all",):
        return views
    if not cameras or not set(cameras).issubset(views):
        raise ValueError(f"Available cameras for {task}: {list(views)}")
    return tuple(dict.fromkeys(cameras))


def save_points(directory: Path, points: NDArray[Any], index: int, timestamp: float) -> None:
    if index == 0:
        directory.mkdir(parents=True)
    np.savez_compressed(directory / f"{index:06d}.npz", points=points, frame_index=index, timestamp=timestamp)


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
    scene: DexManiSimReplay | DexJoCoReplay,
    actions: NDArray[Any],
    *,
    fps: float | None,
    width: int,
    height: int,
    views: Sequence[str],
    modalities: set[str],
    stride: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Stream the video at every step. Save sensor arrays at the chosen stride and final step."""
    dt = scene.dt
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

    model_clouds = scene.read_model_clouds if "model_point_cloud" in modalities else None
    depths = {}
    if "depth" in modalities:
        frames["depth_unit"] = scene.depth_unit
        max_keyframes = (len(actions) + stride - 1) // stride + 1
        shape = (max_keyframes, height, width)
        depths = depth_buffers(directory, views, shape, scene.depth_dtype)
    with ExitStack() as resources:
        writers = {}
        if "rgb" in modalities:
            fps = scene.fps if fps is None else fps
            frames["fps"] = fps
            for name in views:
                (directory / "rgb" / name).mkdir(parents=True)
                video = open_video(directory / "videos" / f"{name}.mp4", fps, width, height)
                writers[name] = resources.enter_context(video)

        def capture(index: int, *, final: bool = False) -> None:
            timestamp = index * dt
            keyframe = final or index % stride == 0
            if keyframe:
                keyframes.append(index)
                if model_clouds is not None:
                    for role, cloud in model_clouds().items():
                        save_points(directory / "model_point_cloud" / role, cloud, index, timestamp)
            elif not writers:
                return
            fields = keyframe_fields if keyframe else video_fields
            if index == 0:
                fields = fields | {"camera_intrinsic"}
            for name in views:
                data = scene.read_camera(name, fields)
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

        for step, action in enumerate(actions, start=1):
            capture(step - 1)
            terminated, truncated, info = scene.step(action)
            if terminated or truncated:
                break
        outcome = {**scene.outcome(info), "terminated": bool(terminated), "truncated": bool(truncated)}
        capture(step, final=True)

    if depths:
        save_depths(directory, depths, scene.depth_limits, keyframes, dt)
    frames["frame_count"] = step + 1
    return frames, outcome
