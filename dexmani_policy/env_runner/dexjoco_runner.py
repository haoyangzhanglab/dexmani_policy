from pathlib import Path

from dexmani_policy.common.config import dexjoco_observation_processing
from dexmani_policy.common.io_util import cleanup_on_exit
from dexmani_policy.common.pytorch_util import set_seed
from dexmani_policy.env_runner.sim_runner import EpisodeRunner
from dexmani_policy.evaluation.artifact import DEXJOCO_RNG_NAMES


class DexJoCoRunner(EpisodeRunner):
    simulator = "dexjoco"
    replay_action_space = "rotvec"
    env_rebuild_interval = 0

    def __init__(self, *args, data_processing, env_rebuild_interval=0, **kwargs):
        super().__init__(*args, **kwargs)
        if env_rebuild_interval not in (None, 0):
            raise ValueError("DexJoCo uses one environment per eval_seed and requires env_rebuild_interval=0")
        if self.skip_intermediate_observations:
            raise ValueError("--skip-intermediate-observations requires DexManiSim")
        self.data_processing = data_processing

    def run(self, *, eval_dir: Path, eval_seed: int, episodes_per_seed: int,
            video: bool = False, save_replay: bool = False):
        from dexjoco.policy_env import DexJoCoEnv

        set_seed(eval_seed)
        env = DexJoCoEnv(
            self.task_name, sensor_modalities=self.sensor_modalities,
            action_format=self.replay_action_space, seed=eval_seed,
            record_video=video, **self.env_kwargs,
        )
        with cleanup_on_exit(env.close):
            self._validate_env(env)
            for index in range(episodes_per_seed):
                replay_state = None
                if save_replay:
                    replay_state = {"rng_before_reset": {
                        name: getattr(env.unwrapped, name).get_state() for name in DEXJOCO_RNG_NAMES
                    }}
                observation, reset_info = env.reset()
                if replay_state is not None:
                    replay_state["initial_state"] = reset_info["initial_state"]
                yield self._episode_result(
                    env, observation, eval_seed=eval_seed, index=index, video=video, eval_dir=eval_dir,
                    replay_state=replay_state,
                )

    def _validate_env(self, env):
        processing = dexjoco_observation_processing(env.data_processing, self.sensor_modalities)
        if processing != self.data_processing:
            raise ValueError(f"DexJoCo observation mismatch: checkpoint={self.data_processing}, environment={processing}")
        super()._validate_env(env)
        self.camera = env.camera
