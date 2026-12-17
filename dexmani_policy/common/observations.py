"""Shared sensor layouts for demonstrations and deployment."""

import numpy as np
import torch

from dexmani_policy.common.camera import prepare_rgb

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


def observation_tensors(
    batch: dict[str, np.ndarray], rgb_config: dict | None, *, color_aug=None, seeds=None,
) -> dict[str, torch.Tensor]:
    """Keep calibrated frames at the resolution of their intrinsics until encoding."""
    obs = {key: torch.from_numpy(values) for key, values in batch.items()}
    if "rgb" in obs:
        resize = None if "camera_intrinsic" in obs else rgb_config
        obs["rgb"] = prepare_rgb(obs["rgb"], resize, color_aug, seeds)
    return obs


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
        channels = width or 3
        if len(shape) != 2 or not shape[0] or shape[1] < channels:
            raise ValueError(f"{name} requires frame shape (N>0, C>={channels}), got {shape}")
    elif name == "rgb":
        if array.dtype != np.uint8 or len(shape) != 3 or shape[2] != 3:
            raise ValueError(f"Expected uint8 RGB frames (H, W, 3), got {array.dtype} {shape}")
    elif name in ("proprio", "action", "action_ee", "action_rotvec") and (len(shape) != 1 or not shape[0]):
        raise ValueError(f"{name} requires one nonempty vector per frame, got {shape}")
    elif width is not None and shape[-1] != width:
        raise ValueError(f"{name} requires feature width {width}, got frame shape {shape}")


def validate_frames(name: str, frames: np.ndarray) -> None:
    if name == "rgb":
        return  # uint8
    if not np.isfinite(frames).all():
        raise ValueError(f"Nonfinite {name} values")
    if name == "camera_intrinsic":
        if not (frames[..., 6:] == (0, 0, 1)).all():
            raise ValueError("OpenCV camera_intrinsic must have last row [0, 0, 1]")
        if (frames[..., 0] <= 0).any() or (frames[..., 4] <= 0).any():
            raise ValueError("OpenCV camera_intrinsic requires positive focal lengths fx and fy")
    elif name == "camera_extrinsic":
        rotation = frames.reshape(-1, 3, 4)[..., :3]
        if not rotation.any(axis=-1).all():
            raise ValueError("OpenCV camera_extrinsic contains a missing rotation axis")
    elif name in POINT_CLOUD_FIELDS:
        if not frames[..., :3].any(axis=(1, 2)).all():
            raise ValueError(f"{name} contains a frame with all XYZ zero")
        if frames.shape[-1] == 6:
            rgb = frames[..., 3:]
            if rgb.min() < 0 or rgb.max() > 1:
                raise ValueError(f"{name} requires XYZRGB colors in [0, 1]")
