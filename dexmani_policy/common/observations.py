"""Shared sensor layouts for demonstrations and deployment."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from typing_extensions import NotRequired, TypedDict

if TYPE_CHECKING:
    import zarr


class PolicyBatch(TypedDict):
    """A history of sensor frames paired with its full action window."""

    obs: dict[str, torch.Tensor]
    action: torch.Tensor
    action_valid: NotRequired[torch.Tensor]


class CordViPBatch(TypedDict):
    """Joint-history supervision with optional per-point contact labels."""

    obs: dict[str, torch.Tensor]
    joint_history_mask: torch.Tensor
    contact_map: NotRequired[torch.Tensor]


FIXED_OBSERVATION_SHAPES: dict[str, tuple[int, ...]] = {
    "joint_state": (19,),
    "camera_intrinsic": (9,),
    "camera_extrinsic": (12,),
}
POINT_CLOUD_FIELDS = frozenset({"point_cloud", "hand_pointcloud", "object_pointcloud"})
CORDVIP_FIELDS = ("hand_pointcloud", "object_pointcloud", "joint_state")


def frame_dtype(name: str) -> type[np.uint8] | type[np.float32]:
    """Canonical dtype shared by demonstrations and live sensor histories."""
    return np.uint8 if name == "rgb" else np.float32


def rgb_preprocessing(encoder: dict[str, Any]) -> dict[str, Any] | None:
    """Select the image resize parameters shared by offline and live observations."""
    rgb = encoder.get("rgb")
    if rgb is None:
        return None
    return {key: rgb[key] for key in ("image_size", "interpolation", "antialias")}


def observation_tensors(
    batch: dict[str, NDArray[Any]],
    rgb_config: dict[str, Any] | None,
    *,
    color_aug: torch.nn.Module | None = None,
    seeds: Sequence[int] = (),
) -> dict[str, torch.Tensor]:
    """Convert a sensor batch and fit RGB to the encoder before padding."""
    obs = {key: torch.from_numpy(values) for key, values in batch.items()}
    if "rgb" not in obs:
        return obs

    assert rgb_config is not None
    rgb = obs["rgb"].movedim(-1, 2)
    height, width = rgb_config["image_size"]
    h, w = rgb.shape[-2:]
    scale = min(height / h, width / w)
    size = max(1, round(h * scale)), max(1, round(w * scale))
    if size != (h, w):
        rgb = F.interpolate(
            rgb.flatten(0, 1),
            size=size,
            mode=rgb_config["interpolation"],
            align_corners=False,
            antialias=rgb_config["antialias"],
        ).unflatten(0, rgb.shape[:2])
    if color_aug is not None:
        # Share color jitter across a window and exclude padding from color statistics.
        with torch.random.fork_rng(devices=[]):
            for window, seed in zip(rgb, seeds, strict=True):
                torch.default_generator.manual_seed(seed)
                window.copy_(color_aug(window))
    dh, dw = height - size[0], width - size[1]
    if dh or dw:
        top, left = dh // 2, dw // 2
        rgb = F.pad(rgb, (left, dw - left, top, dh - top))
    obs["rgb"] = rgb
    return obs


def dexjoco_observation_processing(data_processing: dict[str, Any], sensor_modalities: Sequence[str]) -> dict[str, Any]:
    fields = set(sensor_modalities)
    if "point_cloud" in fields:
        fields.add("rgb")  # The render size also determines the sampled point cloud.
    return {key: data_processing[key] for key in sorted(fields)}


def validate_frame_array(name: str, array: "NDArray[Any] | zarr.Array", *, width: int | None = None) -> None:
    """Check a Zarr array or live history without reading its frame data."""
    if array.dtype.kind not in "uif":
        raise ValueError(f"{name} requires numeric input, got {array.dtype}")
    shape = array.shape[1:]
    if name in POINT_CLOUD_FIELDS:
        channels = width if width is not None else 3
        if len(shape) != 2 or not shape[0] or shape[1] < channels:
            raise ValueError(f"{name} requires frame shape (N>0, C>={channels}), got {shape}")
    elif name in FIXED_OBSERVATION_SHAPES:
        expected = FIXED_OBSERVATION_SHAPES[name]
        if shape != expected:
            raise ValueError(f"{name} requires frame shape {expected}, got {shape}")
    elif name == "rgb":
        if array.dtype != np.uint8 or len(shape) != 3 or shape[2] != 3:
            raise ValueError(f"Expected uint8 RGB frames (H, W, 3), got {array.dtype} {shape}")
    elif len(shape) != 1 or not shape[0] or (width is not None and shape[0] != width):
        raise ValueError(f"{name} requires one feature vector per frame, got {shape}")


def validate_frames(name: str, frames: NDArray[Any]) -> None:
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
