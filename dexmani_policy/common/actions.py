"""Robot action layouts and control timing."""

import numpy as np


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
