"""Export replay frames, depth, camera calibration and point clouds."""

from __future__ import annotations

from collections.abc import Callable, Sequence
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
    from dexmani_policy.evaluation.replay.dexjoco import DexJoCoReplay
    from dexmani_policy.evaluation.replay.dexmani_sim import DexManiSimReplay

DepthBuffers = dict[str, tuple[NDArray[Any], NDArray[np.bool_]]]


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


def frame_metadata(modalities: set[str], dt: float, *, resolution: tuple[int, int] | None, rrd: bool) -> dict[str, Any]:
    """Describe exported frames, omitting calibration and spatial units embedded in Rerun."""
    metadata: dict[str, Any] = {
        "keyframe_indices": [],
        "modalities": sorted(modalities),
        "dt": dt,
        "timestamp_unit": "s",
    }
    if resolution is not None:
        width, height = resolution
        metadata.update(width=width, height=height)
        if not rrd:
            metadata.update(
                calibration={},
                camera_intrinsic="OpenCV K, integer pixel centers",
                camera_extrinsic="world to OpenCV camera [R|t], m",
            )

    if not rrd and modalities & {"point_cloud", "model_point_cloud"}:
        metadata["point_cloud"] = {"frame": "world", "xyz_unit": "m", "rgb_range": [0, 1]}
    return metadata


def replay_actions(
    scene: DexManiSimReplay | DexJoCoReplay, actions: NDArray[Any], capture: Callable[[int], None]
) -> tuple[int, dict[str, Any]]:
    """Match the pre-action observation timing of demonstrations, even on early termination."""
    for step, action in enumerate(actions, start=1):
        capture(step - 1)
        terminated, truncated, info = scene.step(action)
        if terminated or truncated:
            break

    outcome = {**scene.outcome(info), "terminated": bool(terminated), "truncated": bool(truncated)}
    return step, outcome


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
    rrd: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Export synchronized keyframes and the final state, with full-rate video for file exports."""
    dt = scene.dt
    keyframe_fields = frozenset(modalities.intersection(CAMERA_MODALITIES) | {"camera_extrinsic"})
    video_fields = frozenset({"rgb", "camera_extrinsic"})

    frames = frame_metadata(modalities, dt, resolution=(width, height) if views else None, rrd=rrd)
    keyframes: list[int] = frames["keyframe_indices"]

    read_model_clouds = scene.read_model_clouds if "model_point_cloud" in modalities else None
    depths = {}
    if "depth" in modalities:
        frames["depth_unit"] = scene.depth_unit
        if rrd:
            frames["depth_limits"] = scene.depth_limits
        else:
            max_keyframes = (len(actions) + stride - 1) // stride + 1
            shape = (max_keyframes, height, width)
            depths = depth_buffers(directory, views, shape, scene.depth_dtype)

    with ExitStack() as resources:
        writers = {}
        if rrd:
            from dexmani_policy.evaluation.replay import rerun_log

            path = directory / "frames.rrd"
            frames["recording"] = path.name
            resources.enter_context(rerun_log.recording(path))
        elif "rgb" in modalities:
            fps = scene.fps if fps is None else fps
            frames["fps"] = fps
            for name in views:
                (directory / "rgb" / name).mkdir(parents=True)
                video_path = directory / "videos" / f"{name}.mp4"
                video = open_video(video_path, fps=fps, width=width, height=height)
                writers[name] = resources.enter_context(video)

        def save_camera(name: str, index: int, fields: frozenset[str], *, keyframe: bool) -> None:
            # Reuse the same observation to avoid rendering video and keyframes separately.
            frame = scene.read_camera(name, fields)
            if index == 0:
                image_fields = fields & {"rgb", "depth"}
                if any(frame[key].shape[:2] != (height, width) for key in image_fields):
                    raise ValueError(f"{name} images do not match the requested calibration size")

            if rrd:
                rerun_log.log_camera(name, frame, fields, width=width, height=height, depth_unit=scene.depth_unit)
                return

            calibration = frames["calibration"]
            if index == 0:
                intrinsic = frame["camera_intrinsic"].reshape(3, 3).tolist()
                calibration[name] = {"intrinsics": intrinsic, "extrinsics": []}
            extrinsic = frame["camera_extrinsic"].reshape(3, 4).tolist()
            calibration[name]["extrinsics"].append(extrinsic)

            if writers:
                writers[name].write_frame(frame["rgb"])
                if keyframe:
                    iio.imwrite(directory / "rgb" / name / f"{index:06d}.png", frame["rgb"], plugin="opencv")

            if "depth" in fields:
                depth_values, valid_masks = depths[name]
                keyframe_index = len(keyframes) - 1
                np.copyto(depth_values[keyframe_index], frame["depth"], casting="no")
                valid_masks[keyframe_index] = frame["valid_mask"]

            if "point_cloud" in fields:
                save_points(directory / "point_cloud" / name, frame["point_cloud"], index, index * dt)

        def capture(index: int, *, final: bool = False) -> None:
            keyframe = final or index % stride == 0
            if keyframe:
                keyframes.append(index)
                if rrd:
                    rerun_log.set_time(index, dt)

                if read_model_clouds is not None:
                    for role, cloud in read_model_clouds().items():
                        if rrd:
                            rerun_log.log_points(f"world/model/{role}", cloud)
                        else:
                            save_points(directory / "model_point_cloud" / role, cloud, index, index * dt)
            elif not writers:
                return

            fields = keyframe_fields if keyframe else video_fields
            if index == 0:
                fields = fields | {"camera_intrinsic"}
            for name in views:
                save_camera(name, index, fields, keyframe=keyframe)

        step, outcome = replay_actions(scene, actions, capture)
        capture(step, final=True)

    if depths:
        save_depths(directory, depths, scene.depth_limits, keyframes, dt)

    frames["frame_count"] = step + 1
    return frames, outcome
