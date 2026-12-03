from dexmani_policy.env_runner.sim_runner import SimRunner


def observation_processing(data_processing, sensor_modalities):
    fields = set(sensor_modalities)
    if "point_cloud" in fields:
        fields.add("rgb")  # The render size also determines the sampled point cloud.
    missing = fields - data_processing.keys()
    if missing:
        raise ValueError(f"Missing DexJoCo observation processing metadata for {sorted(missing)}")
    return {key: data_processing[key] for key in sorted(fields)}


class DexJoCoRunner(SimRunner):
    default_env_rebuild_interval = 0
    # LeRobot seeds Torch once for the run. Environment reset seeds advance independently.
    seed_action_noise_per_episode = False

    def __init__(self, *args, data_processing, **kwargs):
        super().__init__(*args, **kwargs)
        self.data_processing = data_processing

    def _make_env(self, *, record_video: bool):
        from dexjoco.policy_env import DexJoCoEnv

        return DexJoCoEnv(
            self.task_name, sensor_modalities=self.sensor_modalities,
            action_format="rotvec",
            record_video=record_video, **self.env_kwargs,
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
            "action_format": env.unwrapped.action_format, "policy_rng": "seed_once_per_run",
        }
