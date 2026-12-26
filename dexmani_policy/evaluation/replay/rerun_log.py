"""Stream calibrated replay keyframes to a local Rerun recording."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import rerun as rr
from numpy.typing import NDArray


@contextmanager
def recording(path: Path) -> Iterator[None]:
    stream = rr.new_recording("DexMani")
    try:
        with stream:
            rr.save(path)
            rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
            yield
    finally:
        rr.disconnect(recording=stream)


def set_time(step: int, dt: float) -> None:
    rr.set_time("step", sequence=step)
    rr.set_time("sim_time", duration=step * dt)


def log_points(path: str, points: NDArray[Any]) -> None:
    colors = None
    if points.shape[1] == 6:
        rgb = points[:, 3:]
        # Points3D displays 8-bit colors. Keep the original values for quantitative analysis.
        rr.log(f"{path}/rgb", rr.Tensor(np.ascontiguousarray(rgb)))
        colors = np.rint(rgb.clip(0, 1) * 255).astype(np.uint8)
    rr.log(path, rr.Points3D(points[:, :3], colors=colors))


def log_camera(
    name: str, data: dict[str, NDArray[Any]], fields: frozenset[str], width: int, height: int, depth_unit: str
) -> None:
    path = f"world/cameras/{name}"
    if "camera_intrinsic" in fields:
        intrinsic = data["camera_intrinsic"].reshape(3, 3)
        rr.log(path, rr.Pinhole(image_from_camera=intrinsic, resolution=[width, height]), static=True)
    # Both simulators provide world-to-camera OpenCV extrinsics. Points are already in world space.
    extrinsic = data["camera_extrinsic"].reshape(3, 4)
    rr.log(
        path,
        rr.Transform3D(
            mat3x3=extrinsic[:, :3], translation=extrinsic[:, 3], relation=rr.TransformRelation.ChildFromParent
        ),
    )
    if "rgb" in fields:
        rr.log(f"{path}/rgb", rr.Image(data["rgb"]))
    if "depth" in fields:
        rr.log(f"{path}/depth", rr.DepthImage(data["depth"], meter=1000 if depth_unit == "mm" else 1))
        rr.log(f"{path}/valid_mask", rr.Image(data["valid_mask"].astype(np.uint8) * 255))
    if "point_cloud" in fields:
        log_points(f"world/points/{name}", data["point_cloud"])
