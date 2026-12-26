"""Simulation settings shared by closed-loop evaluation and control replay."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

# Capture these streams before reset so replay draws the same randomized scene.
DEXJOCO_RNG_NAMES = ("reset_rng", "dynamics_rng", "visual_rng")
# DexManiSim resets contact forces each step, so skipped frames need no tactile samples.
DEXMANI_SIM_PHYSICS = {"collect_tactile": False}


def dexjoco_fps(env: Any) -> float:
    return env.metadata["render_fps"]


def dexmani_sim_fps(env: Any) -> float:
    return 1 / env.dt


def initial_scene_state(env: Any) -> NDArray[Any]:
    """Compare robot joints and actual rigid poses *after* DexManiSim has settled."""
    objects = (
        env.manipulated_objects + env.goal_related_objects + env.additional_stability_objects + env.clutter_objects
    )
    poses = (entity.get_pose() for obj in objects for entity in env.object_entities(obj))
    return np.concatenate([env.robot.get_qpos(), *(pose.to_transformation_matrix()[:3].ravel() for pose in poses)])
