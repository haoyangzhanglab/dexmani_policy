import math

import numpy as np

TACTILE_FEATURE_SHAPES = {
    "finger_tactile_force": (5, 3),
    "taxel_tactile_force": (5, 120, 3),
}
FIXED_OBSERVATION_SHAPES: dict[str, tuple[int, ...]] = {
    **TACTILE_FEATURE_SHAPES,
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


def instantiate_policy(cfg):
    from hydra.utils import instantiate

    options = {"use_aux_ee": cfg["use_aux_ee"]} if "use_aux_ee" in cfg else {}
    return instantiate(
        cfg["agent"], horizon=cfg["horizon"], n_obs_steps=cfg["n_obs_steps"],
        n_action_steps=cfg["n_action_steps"], _convert_="all", **options,
    )


def dexjoco_observation_processing(data_processing, sensor_modalities):
    fields = set(sensor_modalities)
    if "point_cloud" in fields:
        fields.add("rgb")  # The render size also determines the sampled point cloud.
    return {key: data_processing[key] for key in sorted(fields)}


def validate_ddim_steps(steps: int, name: str, *, num_training_steps: int) -> int:
    if positive_int(steps, name) == 1:
        raise ValueError(f"{name} must be at least 2 for leading DDIM; 1 NFE starts at t=0")
    if steps > num_training_steps:
        raise ValueError(f"{name} ({steps}) exceeds DDIM num_training_steps ({num_training_steps})")
    return steps


def validate_observation_shape(name: str, shape: tuple[int, ...], *, width: int | None = None) -> None:
    """Validate the stored or supplied shape of one observation frame."""
    if name in FIXED_OBSERVATION_SHAPES:
        expected = FIXED_OBSERVATION_SHAPES[name]
        if shape != expected:
            raise InvalidObservationError(f"{name} requires frame shape {expected}, got {shape}")
    elif name in POINT_CLOUD_FIELDS:
        channels = max(3, width or 0)
        if len(shape) != 2 or not shape[0] or shape[1] < channels:
            raise InvalidObservationError(f"{name} requires frame shape (N>0, C>={channels}), got {shape}")
    elif name == "rgb":
        if len(shape) != 3 or shape[2] != 3 or min(shape[:2]) <= 0:
            raise InvalidObservationError(f"RGB requires frame shape (H, W, 3), got {shape}")
    elif name == "proprio" and (len(shape) != 1 or not shape[0]):
        raise InvalidObservationError(f"proprio requires one vector per frame, got {shape}")
    elif width is not None and (not shape or shape[-1] != width):
        raise InvalidObservationError(f"{name} requires feature width {width}, got frame shape {shape}")


def validate_point_cloud(name, points, *, width=None, describe_frame=None) -> None:
    """Check every raw [..., N, C] frame, after selecting the consumed channels."""
    validate_observation_shape(name, tuple(points.shape[-2:]), width=width)
    is_numpy = isinstance(points, np.ndarray)
    finite = np.isfinite(points) if is_numpy else points.isfinite()
    finite = finite.all(axis=(-2, -1))
    has_xyz = points[..., :3].any(axis=(-2, -1)) != 0
    valid = finite & has_xyz
    if valid.all():
        return
    # Resolve source rows and point/channel indices only on failure.
    flags = valid if is_numpy else valid.cpu().numpy()
    frame = np.unravel_index(flags.argmin(), flags.shape)
    location = describe_frame(*frame) if describe_frame is not None else f"frame={frame}"
    reason = "all XYZ are zero"
    if not finite[frame]:
        points_at_frame = points[frame]
        mask = np.isfinite(points_at_frame) if is_numpy else points_at_frame.isfinite().cpu().numpy()
        point, channel = np.unravel_index(mask.argmin(), mask.shape)
        reason = f"nonfinite channel (NaN/Inf), point={point}, channel={channel}"
    raise InvalidObservationError(f"{name}: {reason}, {location}")


def positive_float(value: float, name: str) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return float(value)


def positive_int(value: int, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def validate_loss_weights(weights: tuple[float, ...]) -> None:
    if not all(0 <= weight < math.inf for weight in weights) or not any(weights):
        raise ValueError("Loss weights must be finite, nonnegative, and at least one positive")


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
