from collections.abc import Generator
from contextlib import closing
from pathlib import Path
from typing import Any

from dexmani_policy.common.config import dexjoco_observation_processing
from dexmani_policy.common.pytorch_util import set_seed
from dexmani_policy.env_runner.sim_runner import EpisodeRunner
from dexmani_policy.evaluation.artifact import DEXJOCO_RNG_NAMES


class DexJoCoRunner(EpisodeRunner):
    simulator = "dexjoco"

    def __init__(self, *args, data_processing, env_kwargs=None, env_rebuild_interval=0, **kwargs):
        # DexJoCo rand_obj samples the layout at reset with visual and dynamics randomization off.
        env_kwargs = {**(env_kwargs or {}), "randomize": False, "randomize_dynamics": False}
        super().__init__(*args, env_kwargs=env_kwargs, **kwargs)
        if env_rebuild_interval not in (None, 0):
            raise ValueError("DexJoCo uses one environment per eval_seed and requires env_rebuild_interval=0")
        if self.skip_intermediate_observations:
            raise ValueError("--skip-intermediate-observations requires DexManiSim")
        self.data_processing = data_processing

    def run(self, *, eval_dir: Path, eval_seed: int, episodes_per_seed: int,
            video: bool = False, save_replay: bool = False) -> Generator[dict[str, Any], None, None]:
        from dexjoco.policy_env import DexJoCoEnv

        set_seed(eval_seed)
        env_kwargs = {
            **self.env_kwargs, "sensor_modalities": tuple(self.observation_dims),
            "action_format": "rotvec", "seed": eval_seed, "record_video": video,
        }
        with closing(DexJoCoEnv(self.task_name, **env_kwargs)) as env:
            self.validate_env(env)
            for index in range(episodes_per_seed):
                replay_state = None
                if save_replay:
                    replay_state = {"rng_before_reset": {
                        name: getattr(env.unwrapped, name).get_state() for name in DEXJOCO_RNG_NAMES
                    }}
                observation, reset_info = env.reset()
                if replay_state is not None:
                    replay_state["initial_state"] = reset_info["initial_state"]
                yield self.episode_result(
                    env, observation, eval_seed=eval_seed, index=index, video=video, eval_dir=eval_dir,
                    replay_state=replay_state,
                )

    def validate_env(self, env):
        processing = dexjoco_observation_processing(env.data_processing, self.observation_dims)
        if processing != self.data_processing:
            raise ValueError(f"DexJoCo observation mismatch: checkpoint={self.data_processing}, environment={processing}")
        super().validate_env(env)
