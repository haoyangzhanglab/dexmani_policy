import math

import numpy as np

FIXED_OBSERVATION_SHAPES: dict[str, tuple[int, ...]] = {
    "finger_tactile_force": (5, 3),
    "joint_state": (19,),
    "eef_pose": (9,),
    "fingertip_xyz": (5, 3),
    "camera_intrinsic": (9,),
    "camera_extrinsic": (12,),
}
POINT_CLOUD_FIELDS = frozenset({"point_cloud", "hand_pointcloud", "object_pointcloud"})
CALIBRATED_POINT_CLOUD_FIELDS = frozenset({"point_cloud", "rgb", "camera_intrinsic", "camera_extrinsic"})


class InvalidObservationError(ValueError):
    """A sensor observation cannot be used as policy input."""


def arm_hand_dims(action_dim: int) -> tuple[int, int]:
    if action_dim == 19:
        return 7, 12  # xArm joints and XHand joints
    if action_dim == 22:
        return 6, 16  # DexJoCo XYZ + rotvec and Allegro joints
    raise ValueError(f"Unsupported single-arm action layout with {action_dim} dimensions")


def dexjoco_observation_processing(data_processing, sensor_modalities):
    fields = set(sensor_modalities)
    if "point_cloud" in fields:
        fields.add("rgb")  # The render size also determines the sampled point cloud.
    return {key: data_processing[key] for key in sorted(fields)}


def validate_frame_array(name: str, array, *, width: int | None = None) -> None:
    """Check a Zarr array or live history without reading its frame data."""
    if array.ndim < 2 or array.dtype.kind not in "uif":
        raise InvalidObservationError(f"{name} requires numeric (T, ...) input, got {array.shape}, {array.dtype}")
    shape = array.shape[1:]
    if name in FIXED_OBSERVATION_SHAPES:
        expected = FIXED_OBSERVATION_SHAPES[name]
        if shape != expected:
            raise InvalidObservationError(f"{name} requires frame shape {expected}, got {shape}")
    elif name in POINT_CLOUD_FIELDS:
        channels = max(3, width or 0)
        if len(shape) != 2 or not shape[0] or shape[1] < channels:
            raise InvalidObservationError(f"{name} requires frame shape (N>0, C>={channels}), got {shape}")
    elif name == "rgb":
        if array.dtype != np.uint8:
            raise InvalidObservationError("RGB requires dtype uint8")
        if len(shape) != 3 or shape[2] != 3 or min(shape[:2]) <= 0:
            raise InvalidObservationError(f"RGB requires frame shape (H, W, 3), got {shape}")
    elif name in ("proprio", "action", "action_ee", "action_rotvec") and (len(shape) != 1 or not shape[0]):
        raise InvalidObservationError(f"{name} requires one nonempty vector per frame, got {shape}")
    elif width is not None and shape[-1] != width:
        raise InvalidObservationError(f"{name} requires feature width {width}, got frame shape {shape}")


def validate_frames(name, frames, rows=None, *, start_dim=0) -> None:
    """Check selected values and report their indices in the original array."""
    if name == "rgb":
        return  # uint8
    finite = np.isfinite(frames)
    if not finite.all():
        frame, *channel = np.unravel_index(finite.argmin(), finite.shape)
        channel[0] += start_dim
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
    raise InvalidObservationError(f"{name}: {reason}, {location}")


def positive_float(value: float, name: str) -> float:
    if not 0 < value < math.inf:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return float(value)


def nonnegative_float(value: float, name: str) -> float:
    if not 0 <= value < math.inf:
        raise ValueError(f"{name} must be finite and nonnegative, got {value!r}")
    return float(value)


def positive_int(value: int, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def validate_control_dt(dt, expected):
    if not np.isclose(dt, expected, rtol=1e-6, atol=1e-9):
        raise ValueError(f"Control period mismatch: expected {expected} s, got {dt} s")


def validate_action_window(horizon: int, n_obs_steps: int, n_action_steps: int) -> None:
    for name, value in (
        ("horizon", horizon),
        ("n_obs_steps", n_obs_steps),
        ("n_action_steps", n_action_steps),
    ):
        positive_int(value, name)
    future_steps = horizon - n_obs_steps + 1
    if n_action_steps > future_steps:
        raise ValueError(
            f"n_action_steps ({n_action_steps}) exceeds future_steps ({future_steps}) "
            "for the configured horizon and n_obs_steps"
        )
