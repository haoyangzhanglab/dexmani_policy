"""Shared sensor layouts for demonstrations and deployment."""

import numpy as np

NUM_FINGERTIPS = 5
NUM_HAND_KEYPOINTS = 1 + NUM_FINGERTIPS  # wrist and fingertips

FIXED_OBSERVATION_SHAPES: dict[str, tuple[int, ...]] = {
    "finger_tactile_force": (NUM_FINGERTIPS, 3),
    "joint_state": (19,),
    "eef_pose": (9,),
    "fingertip_xyz": (NUM_FINGERTIPS, 3),
    "camera_intrinsic": (9,),
    "camera_extrinsic": (12,),
}
POINT_CLOUD_FIELDS = frozenset({"point_cloud", "hand_pointcloud", "object_pointcloud"})
CALIBRATED_POINT_CLOUD_FIELDS = frozenset({"point_cloud", "rgb", "camera_intrinsic", "camera_extrinsic"})


def frame_dtype(name):
    """Canonical dtype shared by demonstrations and live sensor histories."""
    return np.uint8 if name == "rgb" else np.float32


def dexjoco_observation_processing(data_processing, sensor_modalities):
    fields = set(sensor_modalities)
    if "point_cloud" in fields:
        fields.add("rgb")  # The render size also determines the sampled point cloud.
    return {key: data_processing[key] for key in sorted(fields)}


def validate_frame_array(name: str, array, *, width: int | None = None) -> None:
    """Check a Zarr array or live history without reading its frame data."""
    if array.ndim < 2 or array.dtype.kind not in "uif":
        raise ValueError(f"{name} requires numeric (T, ...) input, got {array.shape}, {array.dtype}")
    shape = array.shape[1:]
    if name in FIXED_OBSERVATION_SHAPES:
        expected = FIXED_OBSERVATION_SHAPES[name]
        if shape != expected:
            raise ValueError(f"{name} requires frame shape {expected}, got {shape}")
    elif name in POINT_CLOUD_FIELDS:
        channels = max(3, width or 0)
        if len(shape) != 2 or not shape[0] or shape[1] < channels:
            raise ValueError(f"{name} requires frame shape (N>0, C>={channels}), got {shape}")
    elif name == "rgb":
        if array.dtype != np.uint8:
            raise ValueError("RGB requires dtype uint8")
        if len(shape) != 3 or shape[2] != 3 or min(shape[:2]) <= 0:
            raise ValueError(f"RGB requires frame shape (H, W, 3), got {shape}")
    elif name in ("proprio", "action", "action_ee", "action_rotvec") and (len(shape) != 1 or not shape[0]):
        raise ValueError(f"{name} requires one nonempty vector per frame, got {shape}")
    elif width is not None and shape[-1] != width:
        raise ValueError(f"{name} requires feature width {width}, got frame shape {shape}")


def validate_frames(name, frames, rows=None) -> None:
    """Check selected values and report their indices in the original array."""
    if name == "rgb":
        return  # uint8
    finite = np.isfinite(frames)
    if not finite.all():
        frame, *channel = np.unravel_index(finite.argmin(), finite.shape)
        reason = f"nonfinite value at {tuple(channel)}"
    elif name in POINT_CLOUD_FIELDS:
        nonempty = frames[..., :3].any(axis=(1, 2))
        if nonempty.all():
            return
        frame = nonempty.argmin()
        reason = "all XYZ are zero"
    else:
        return
    location = f"row={rows[frame]}" if rows is not None else f"frame={frame}"
    raise ValueError(f"{name}: {reason}, {location}")
