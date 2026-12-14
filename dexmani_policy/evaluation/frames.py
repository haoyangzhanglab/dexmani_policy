"""Export replay frames, depth, camera calibration and point clouds."""

from contextlib import ExitStack
from tempfile import TemporaryFile

import imageio.v3 as iio
import numpy as np

from dexmani_policy.evaluation.recording import open_video

CAMERA_MODALITIES = ("rgb", "depth", "point_cloud")
EXPORT_MODALITIES = (*CAMERA_MODALITIES, "model_point_cloud")


def camera_views(sim, task, cameras):
    # Only DexJoCo renders observations into obs["pixels"] during reset and step.
    views: dict[str, str | None]
    if sim:
        views = {"single_view_camera": None}
    elif task.startswith("bimanual_"):
        views = {"back": "ego", "handcam_rgb_left": "wrist_left", "handcam_rgb_right": "wrist_right"}
    else:
        views = {"front": "ego", "left": "ego_left", "right": "ego_right", "handcam_rgb": "wrist"}
    if tuple(cameras) == ("all",):
        return views
    if not cameras or set(cameras) - views.keys():
        raise ValueError(f"Available cameras for {task}: {list(views)}")
    return {name: views[name] for name in cameras}


def read_camera(env, camera, rgb, fields, far):
    """Return NumPy arrays, retaining the simulator's native depth units."""
    if rgb is None:
        env.scene.update_render()
        data = env.camera.get_data(fields)
        if "depth" in fields:
            data["valid_mask"] = data["depth"] > 0
        if "point_cloud" in fields:
            data["point_cloud"] = data["point_cloud"].cpu().numpy()
        return data

    from dexjoco import policy_env

    cam_id = env.model.camera(camera).id
    data = {"rgb": rgb, "camera_extrinsic": policy_env.camera_extrinsic(env.data, cam_id, origin=np.zeros(3))}
    if "camera_intrinsic" in fields or "point_cloud" in fields:
        data["camera_intrinsic"] = policy_env.camera_intrinsic(*rgb.shape[:2], env.model.cam_fovy[cam_id])
    if fields.isdisjoint({"depth", "point_cloud"}):
        return data

    env.renderer.enable_depth_rendering()
    try:
        depth = env.render_camera(camera)
    finally:
        env.renderer.disable_depth_rendering()
    data["depth"] = depth
    data["valid_mask"] = policy_env.valid_depth(depth, far)
    if "point_cloud" in fields:
        n = np.count_nonzero(data["valid_mask"])
        data["point_cloud"] = policy_env.depth_to_point_cloud(
            rgb, depth, intrinsic=data["camera_intrinsic"], position=env.data.cam_xpos[cam_id],
            rotation=env.data.cam_xmat[cam_id].reshape(3, 3), far=far, num_points=n,
        ) if n else np.empty((0, 6), dtype=np.float32)
    return data


def save_points(directory, points, index, timestamp):
    directory.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(directory / f"{index:06d}.npz", points=points, frame_index=index, timestamp=timestamp)


def depth_buffers(directory, views, shape, dtype):
    # At stride=1 the sampled depths and masks can exceed RAM.
    (directory / "depth").mkdir()

    def allocate(pixel_type):
        with TemporaryFile(dir=directory) as stream:
            return np.memmap(stream, mode="w+", dtype=pixel_type, shape=shape)

    return {name: (allocate(dtype), allocate(np.bool_)) for name in views}


def export_frames(directory, env, observations, *, num_actions, sim, dt, fps, width, height, views, modalities, stride):
    """Stream the video at every step. Save sensor arrays at the chosen stride and final step."""
    keyframes: list[int] = []
    keyframe_fields = frozenset(modalities.intersection(CAMERA_MODALITIES) | {"camera_extrinsic"})
    video_fields = frozenset({"rgb", "camera_extrinsic"})
    calibration: dict[str, dict[str, list]] = {name: {"extrinsics": []} for name in views}
    frames = {"keyframe_indices": keyframes, "modalities": sorted(modalities), "dt": dt, "timestamp_unit": "s"}
    if views:
        # Extrinsics follow video frames when RGB is exported and keyframes otherwise.
        frames.update(width=width, height=height, calibration=calibration,
                      camera_intrinsic="OpenCV K, integer pixel centers",
                      camera_extrinsic="world to OpenCV camera [R|t], m")
    if modalities & {"point_cloud", "model_point_cloud"}:
        frames["point_cloud"] = {"frame": "world", "xyz_unit": "m", "rgb_range": [0, 1]}

    depth_range: dict[str, float] = {}
    if sim and "depth" in modalities:
        depth_range = {"near_m": env.camera.camera.near, "far_m": env.camera.camera.far}
    elif not sim and modalities & {"depth", "point_cloud"}:
        clipping = env.model.vis.map
        extent = env.model.stat.extent
        depth_range = {"near_m": clipping.znear * extent, "far_m": clipping.zfar * extent}
    depths = {}
    if "depth" in modalities:
        frames["depth_unit"] = "mm" if sim else "m"
        max_keyframes = (num_actions + stride - 1) // stride + 1
        shape = (max_keyframes, height, width)
        depths = depth_buffers(directory, views, shape, np.uint16 if sim else np.float32)
    writers = {}
    with ExitStack() as resources:
        if "rgb" in modalities:
            frames["fps"] = fps
            for name in views:
                (directory / "rgb" / name).mkdir(parents=True)
                video = open_video(directory / "videos" / f"{name}.mp4", fps, width, height)
                writers[name] = resources.enter_context(video)

        for index, (obs, outcome) in enumerate(observations):
            timestamp = index * dt
            keyframe = index % stride == 0 or outcome is not None
            if keyframe:
                keyframes.append(index)
                if "model_point_cloud" in modalities:
                    clouds = env.get_observation(("hand_pointcloud", "object_pointcloud"))
                    for role in ("hand", "object"):
                        save_points(
                            directory / "model_point_cloud" / role, clouds[f"{role}_pointcloud"], index, timestamp,
                        )
            elif not writers:
                continue
            fields = keyframe_fields if keyframe else video_fields
            if index == 0:
                fields = fields | {"camera_intrinsic"}
            for name, pixel_key in views.items():
                rgb = obs["pixels"][pixel_key] if pixel_key is not None else None
                data = read_camera(env, name, rgb, fields, depth_range.get("far_m"))
                camera_calibration = calibration[name]
                if index == 0:
                    camera_calibration["intrinsics"] = data["camera_intrinsic"].reshape(3, 3).tolist()
                camera_calibration["extrinsics"].append(data["camera_extrinsic"].reshape(3, 4).tolist())
                if name in writers:
                    rgb = data["rgb"]
                    if rgb.shape != (height, width, 3):
                        raise ValueError(f"{name} rendered RGB shape {rgb.shape}, expected {(height, width, 3)}")
                    writers[name].write_frame(rgb)
                    if keyframe:
                        iio.imwrite(directory / "rgb" / name / f"{index:06d}.png", rgb)
                if "depth" in fields:
                    row = len(keyframes) - 1
                    depth = data["depth"]
                    values, masks = depths[name]
                    if depth.shape != values.shape[1:] or depth.dtype != values.dtype:
                        raise ValueError(f"{name} rendered depth {depth.shape} {depth.dtype}, "
                                         f"expected {values.shape[1:]} {values.dtype}")
                    values[row] = depth
                    masks[row] = data["valid_mask"]
                if "point_cloud" in fields:
                    save_points(directory / "point_cloud" / name, data["point_cloud"], index, timestamp)

    for name, (values, masks) in depths.items():
        np.savez_compressed(
            directory / "depth" / f"{name}.npz", near_m=depth_range["near_m"], far_m=depth_range["far_m"],
            depth=values[:len(keyframes)], valid_mask=masks[:len(keyframes)],
            frame_indices=keyframes, timestamps=np.asarray(keyframes) * dt,
        )
    frames["frame_count"] = index + 1
    return frames, outcome
