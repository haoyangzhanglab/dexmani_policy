"""Robot action layouts and control timing."""

import numpy as np

DEXJOCO_ACTION_DIM = 22  # Per arm: XYZ, a wrist rotation vector and 16 Allegro joint angles.


def validate_action_steps(action_steps: int, future_steps: int) -> int:
    """An execution prefix starts at the current action and must fit in the prediction."""
    if type(action_steps) is not int or not 1 <= action_steps <= future_steps:
        raise ValueError(f"action_steps must be an integer from 1 to {future_steps}")
    return action_steps


def action_window(horizon: int, n_obs_steps: int) -> tuple[int, int]:
    """Return the current action's index and the number of actions available from there."""
    if not 1 <= n_obs_steps <= horizon:
        raise ValueError("Require 1 <= n_obs_steps <= horizon")
    start = n_obs_steps - 1
    return start, horizon - start


def arm_hand_dims(action_dim: int) -> tuple[int, int]:
    if action_dim == 19:
        return 7, 12  # xArm joints and XHand joints
    if action_dim == DEXJOCO_ACTION_DIM:
        return 6, 16
    raise ValueError(f"Unsupported single-arm action layout with {action_dim} dimensions")


def validate_single_arm_dexjoco(action_dim: int, *, state_key: str, state_dim: int) -> None:
    # The measured wrist uses a quaternion, adding one channel relative to the action.
    if action_dim != DEXJOCO_ACTION_DIM or state_key != "proprio" or state_dim != 23:
        raise ValueError("Expected single-arm DexJoCo action_rotvec (22) and proprio (23)")


def validate_control_dt(dt: float, expected: float) -> None:
    if not np.isclose(dt, expected, rtol=1e-6, atol=1e-9):
        raise ValueError(f"Control period mismatch: expected {expected} s, got {dt} s")
