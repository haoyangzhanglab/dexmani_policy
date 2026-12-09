from pathlib import Path

from dexmani_policy.common.io_util import cleanup_on_exit
from dexmani_policy.common.pytorch_util import set_seed
from dexmani_policy.env_runner.sim_runner import EpisodeRunner
from dexmani_policy.evaluation.artifact import DEXJOCO_RNG_NAMES


def observation_processing(data_processing, sensor_modalities):
    fields = set(sensor_modalities)
    if "point_cloud" in fields:
        fields.add("rgb")  # The render size also determines the sampled point cloud.
    missing = fields - data_processing.keys()
    if missing:
        raise ValueError(f"Missing DexJoCo observation processing metadata for {sorted(missing)}")
    return {key: data_processing[key] for key in sorted(fields)}


class DexJoCoRunner(EpisodeRunner):
    simulator = "dexjoco"
    action_space = "rotvec"
    env_rebuild_interval = 0

    def __init__(self, *args, data_processing, env_rebuild_interval=0, **kwargs):
        super().__init__(*args, **kwargs)
        if env_rebuild_interval not in (None, 0):
            raise ValueError("DexJoCo uses one environment per eval_seed and requires env_rebuild_interval=0")
        if self.skip_intermediate_observations:
            raise ValueError("--skip-intermediate-observations requires DexManiSim")
        self.data_processing = data_processing

    def run(self, *, eval_dir: Path, eval_seed: int, episodes_per_seed: int, video: bool = False):
        from dexjoco.policy_env import DexJoCoEnv

        set_seed(eval_seed)
        env = DexJoCoEnv(
            self.task_name, sensor_modalities=self.sensor_modalities,
            action_format="rotvec", seed=eval_seed,
            record_video=video, **self.env_kwargs,
        )
        with cleanup_on_exit(env.close):
            self._validate_env(env)
            for index in range(episodes_per_seed):
                rng_before_reset = {name: getattr(env.unwrapped, name).get_state() for name in DEXJOCO_RNG_NAMES}
                observation, reset_info = env.reset()
                yield self._episode_result(
                    env, observation, eval_seed=eval_seed, index=index, video=video, eval_dir=eval_dir,
                    replay_metadata={"initial_state": reset_info["initial_state"], "rng_before_reset": rng_before_reset,
                                     "simulator_revision": self.benchmark["simulator_revision"]},
                )

    def _validate_env(self, env):
        from dexjoco.policy_env import SIMULATOR_REVISION

        processing = observation_processing(env.data_processing, self.sensor_modalities)
        if processing != self.data_processing:
            raise ValueError(f"DexJoCo observation mismatch: checkpoint={self.data_processing}, environment={processing}")
        super()._validate_env(env)
        self.benchmark = {
            "simulator_revision": SIMULATOR_REVISION, "task": self.task_name,
            "eval_group": "rand_full" if env.unwrapped.randomize else "rand_obj",
            "randomize_dynamics": env.unwrapped.randomize_dynamics,
            "camera": env.camera, "sensor_modalities": self.sensor_modalities,
            "observation_processing": self.data_processing,
            "action_format": env.unwrapped.action_format, "policy_rng": "seed_once_per_eval_seed",
        }
