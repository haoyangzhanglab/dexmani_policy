"""Robot action layouts and control timing."""

import numpy as np

from dexmani_policy.common.validation import positive_int


def validate_action_steps(action_steps: int, future_steps: int) -> int:
    """An execution prefix starts at the current action and must fit in the prediction."""
    if positive_int(action_steps, "action_steps") > future_steps:
        raise ValueError(f"action_steps must not exceed future_steps ({future_steps})")
    return action_steps


def action_window(horizon: int, n_obs_steps: int, n_action_steps: int = 1) -> tuple[int, int]:
    """Return the current action's index and the number of actions available from there."""
    start = positive_int(n_obs_steps, "n_obs_steps") - 1
    future_steps = positive_int(horizon, "horizon") - start
    validate_action_steps(n_action_steps, future_steps)
    return start, future_steps


def arm_hand_dims(action_dim: int) -> tuple[int, int]:
    if action_dim == 19:
        return 7, 12  # xArm joints and XHand joints
    if action_dim == 22:
        return 6, 16  # DexJoCo XYZ + rotvec and Allegro joints
    raise ValueError(f"Unsupported single-arm action layout with {action_dim} dimensions")


def validate_single_arm_dexjoco(action_dim, encoder):
    if action_dim != 22 or encoder["state_key"] != "proprio" or encoder["state_dim"] != 23:
        raise ValueError("Expected single-arm DexJoCo action_rotvec (22) and proprio (23)")


def validate_control_dt(dt, expected):
    if not np.isclose(dt, expected, rtol=1e-6, atol=1e-9):
        raise ValueError(f"Control period mismatch: expected {expected} s, got {dt} s")
