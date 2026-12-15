from collections.abc import Generator
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.common.observations import dexjoco_observation_processing
from dexmani_policy.common.runtime import set_seed
from dexmani_policy.evaluation.runners.base import EpisodeRunner


def blend_action_overlap(previous: np.ndarray, current: np.ndarray) -> None:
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
    simulator = "dexjoco"
    supported_action_keys = ("action_rotvec",)

    def __init__(self, policy, *, env_rebuild_interval=0, blend_actions=False, **kwargs):
        super().__init__(policy, **kwargs)
        info = policy.info
        if info.action_mode != "eef_rotvec":
            raise ValueError("DexJoCo requires action_rotvec")
        if env_rebuild_interval != 0:
            raise ValueError("DexJoCo uses one environment per eval_seed and requires env_rebuild_interval=0")
        if blend_actions:
            if info.control_action_dim not in (22, 44):
                raise ValueError("DexJoCo action blending requires 22 or 44 physical action dimensions")
            if info.future_steps - self.action_steps < 2:
                raise ValueError("--blend-actions requires at least two overlapping actions")
            self.action_blender = blend_action_overlap

        # DexJoCo rand_obj samples the layout at reset with visual and dynamics randomization off.
        self.env_kwargs = {**self.env_kwargs, "randomize": False, "randomize_dynamics": False}
        if "rgb" in info.data_processing:
            rgb = info.data_processing["rgb"]
            height, width = rgb["size"]
            self.env_kwargs.update(rgb_key=rgb["camera"], render_height=height, render_width=width)
        if "point_cloud" in info.data_processing:
            cloud = info.data_processing["point_cloud"]
            self.env_kwargs.update(num_points=cloud["num_points"], workspace=cloud["frame"] == "base")

    def run(self, *, eval_dir: Path, eval_seed: int, episodes_per_seed: int,
            video: bool = False, save_replay: bool = False) -> Generator[dict[str, Any], None, None]:
        from dexjoco.policy_env import DexJoCoEnv

        from dexmani_policy.evaluation.recording import DEXJOCO_RNG_NAMES

        set_seed(eval_seed)
        info = self.policy.info
        env_kwargs = {
            **self.env_kwargs, "sensor_modalities": info.observation_fields,
            "action_format": "rotvec", "seed": eval_seed, "record_video": video,
            "pc_dim": self.policy.observation_dims.get("point_cloud", 6), "device": self.policy.generator.device,
        }
        with closing(DexJoCoEnv(info.task_name, **env_kwargs)) as env:
            validate_control_dt(env.dt, info.control_dt_s)
            processing = dexjoco_observation_processing(env.data_processing, info.observation_fields)
            if processing != info.data_processing:
                raise ValueError(
                    f"DexJoCo observation mismatch: checkpoint={info.data_processing}, environment={processing}"
                )

            for index in range(episodes_per_seed):
                if save_replay:
                    rng = {name: getattr(env.unwrapped, name).get_state() for name in DEXJOCO_RNG_NAMES}
                observation, reset_info = env.reset()
                replay_state = None
                if save_replay:
                    replay_state = {"rng_before_reset": rng, "initial_state": reset_info["initial_state"]}
                # Pair policy noise across runs without reseeding the environment.
                episode_seed = np.random.SeedSequence([eval_seed, index]).generate_state(1).item()
                yield self.run_episode(
                    env, observation, eval_seed=eval_seed, index=index, video=video, eval_dir=eval_dir,
                    replay_state=replay_state, episode_seed=episode_seed,
                )
