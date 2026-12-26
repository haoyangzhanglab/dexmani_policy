"""DexJoCo reset sequences and optional blending of overlapping wrist plans."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import closing
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.common.observations import dexjoco_observation_processing
from dexmani_policy.evaluation.runners.base import Episode, EpisodeRunner
from dexmani_policy.evaluation.simulation import DEXJOCO_RNG_NAMES, dexjoco_fps

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyRuntime


def blend_action_overlap(previous: NDArray[np.float32], current: NDArray[np.float32]) -> None:
    """Blend time-aligned physical actions into the new plan, preserving both endpoints."""
    from scipy.spatial.transform import Rotation

    current[0] = previous[0]
    if len(current) == 2:
        return
    weight = np.linspace(0, 1, len(current))[1:-1, None]
    old, new = previous[1:-1], current[1:-1]
    blended = (1 - weight) * old + weight * new
    # Each arm stores [xyz, rotvec, 16 fingers]. Follow the shortest rotation across ±pi.
    for start in range(3, current.shape[1], 22):
        rot = slice(start, start + 3)
        origin = Rotation.from_rotvec(old[:, rot])
        delta = (origin.inv() * Rotation.from_rotvec(new[:, rot])).as_rotvec()
        blended[:, rot] = (origin * Rotation.from_rotvec(weight * delta)).as_rotvec()
    current[1:-1] = blended


class DexJoCoRunner(EpisodeRunner):
    """Pair policy seeds while drawing layouts from successive resets of one environment."""

    simulator = "dexjoco"
    video_fps = staticmethod(dexjoco_fps)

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

        # DexJoCo rand_obj samples the layout at reset with visual and dynamics randomization off.
        self.env_kwargs.update(randomize=False, randomize_dynamics=False)
        assert info.data_processing is not None
        if "rgb" in info.data_processing:
            rgb = info.data_processing["rgb"]
            height, width = rgb["size"]
            self.env_kwargs.update(rgb_key=rgb["camera"], render_height=height, render_width=width)
        if "point_cloud" in info.data_processing:
            cloud = info.data_processing["point_cloud"]
            self.env_kwargs.update(num_points=cloud["num_points"], workspace=cloud["frame"] == "base")

    @staticmethod
    def episode_plan(eval_seeds: Sequence[int], episodes_per_seed: int) -> dict[int, list[int]]:
        # These seeds pair policy noise only. Layouts come from successive resets of one environment per group.
        return {
            seed: [np.random.SeedSequence([seed, i]).generate_state(1).item() for i in range(episodes_per_seed)]
            for seed in eval_seeds
        }

    def episodes(self, eval_seed: int, episode_seeds: Sequence[int]) -> Generator[Episode, None, None]:
        from dexjoco.policy_env import DexJoCoEnv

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

            for episode_seed in episode_seeds:
                state = None
                if self.save_replay:
                    rng = {name: getattr(env.unwrapped, name).get_state() for name in DEXJOCO_RNG_NAMES}
                    state = {"rng_before_reset": rng}
                observation, reset_info = env.reset()
                if state is not None:
                    state["initial_state"] = reset_info["initial_state"]
                yield episode_seed, env, observation, state
