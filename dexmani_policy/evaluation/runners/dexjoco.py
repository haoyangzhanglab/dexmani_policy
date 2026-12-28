"""DexJoCo reset sequences and optional blending of overlapping wrist plans."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import closing
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.evaluation.runners.base import Episode, EpisodeRunner

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyRuntime

RNG_NAMES = ("reset_rng", "dynamics_rng", "visual_rng")


def blend_action_overlap(previous: NDArray[np.float32], current: NDArray[np.float32]) -> None:
    """Blend time-aligned physical actions into the new plan, preserving both endpoints."""
    from scipy.spatial.transform import Rotation

    # Keep the first command from the previous plan and the last from the new one.
    current[0] = previous[0]
    if len(current) == 2:
        return

    new_weight = np.linspace(0, 1, len(current))[1:-1, None]
    old, new = previous[1:-1], current[1:-1]
    blended = (1 - new_weight) * old + new_weight * new

    # Each arm stores [xyz, rotvec, 16 fingers]. Follow the shortest rotation across ±pi.
    for rot_start in range(3, current.shape[1], 22):
        wrist_slice = slice(rot_start, rot_start + 3)
        previous_rotation = Rotation.from_rotvec(old[:, wrist_slice])
        relative_rotvec = (previous_rotation.inv() * Rotation.from_rotvec(new[:, wrist_slice])).as_rotvec()
        blended[:, wrist_slice] = (previous_rotation * Rotation.from_rotvec(new_weight * relative_rotvec)).as_rotvec()

    current[1:-1] = blended


class DexJoCoRunner(EpisodeRunner):
    """Pair policy seeds while drawing layouts from successive resets of one environment."""

    simulator = "dexjoco"

    def __init__(self, policy: PolicyRuntime, *, blend_actions: bool = False, **kwargs: Any) -> None:
        super().__init__(policy, **kwargs)
        info = policy.info
        if info.action_mode != "eef_rotvec":
            raise ValueError("DexJoCo requires action_rotvec")

        self.protocol_options["blend_actions"] = blend_actions
        if blend_actions:
            if info.future_steps - info.n_action_steps < 2:
                raise ValueError("--blend-actions requires at least two overlapping actions")
            self.action_blender = blend_action_overlap

        if self.env_kwargs["randomize"] is None:
            self.env_kwargs["randomize"] = policy.config["train_group"] == "rand_full"

        if "rgb" in info.data_processing:
            rgb = info.data_processing["rgb"]
            height, width = rgb["size"]
            self.env_kwargs.update(rgb_key=rgb["camera"], render_height=height, render_width=width)
        if "point_cloud" in info.data_processing:
            cloud = info.data_processing["point_cloud"]
            self.env_kwargs.update(num_points=cloud["num_points"], workspace=cloud["frame"] == "base")

    @staticmethod
    def video_fps(env: Any) -> float:
        return env.metadata["render_fps"]

    def episodes(self, eval_seed: int, episode_seeds: Sequence[int]) -> Generator[Episode, None, None]:
        from dexjoco.policy_env import DexJoCoEnv

        from dexmani_policy.common.observations import dexjoco_observation_processing

        info = self.policy.info
        env_kwargs = {
            **self.env_kwargs,
            "sensor_modalities": info.observation_fields,
            "action_format": "rotvec",
            "seed": eval_seed,
            "record_video": self.video,
            "device": self.policy.generator.device,
        }
        if "point_cloud" in info.observation_fields:
            env_kwargs["pc_dim"] = self.policy.observation_shapes["point_cloud"][-1]

        with closing(DexJoCoEnv(info.task_name, **env_kwargs)) as env:
            validate_control_dt(env.dt, info.control_dt_s)
            action_shape = (info.control_action_dim,)
            if env.action_space.shape != action_shape:
                raise ValueError(f"DexJoCo expects action shape {env.action_space.shape}, got {action_shape}")

            processing = dexjoco_observation_processing(env.data_processing, info.observation_fields)
            if processing != info.data_processing:
                raise ValueError("DexJoCo observation preprocessing differs from the training demonstrations")

            # The environment advances its reset RNG across trials. Each episode seed controls policy noise.
            for episode_seed in episode_seeds:
                replay_state = None
                if self.save_replay:
                    rng_before_reset = {name: getattr(env.unwrapped, name).get_state() for name in RNG_NAMES}
                    replay_state = {"rng_before_reset": rng_before_reset}

                observation, reset_info = env.reset()
                if replay_state is not None:
                    replay_state["initial_state"] = reset_info["initial_state"]
                yield episode_seed, env, observation, replay_state
