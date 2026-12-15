import random
from collections.abc import Generator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.common.runtime import set_seed
from dexmani_policy.env_runner.rollout import EpisodeRunner
from dexmani_policy.evaluation.protocol import validate_seeds


class SimRunner(EpisodeRunner):
    simulator = "dexmani_sim"
    supported_action_keys = ("action", "action_ee")

    def __init__(self, policy, *, env_rebuild_interval=25, blend_actions=False, **kwargs):
        from dexmani_sim import DATA_DIR, TACTILE_OBSERVATION_KEYS

        super().__init__(policy, **kwargs)
        if blend_actions:
            raise ValueError("--blend-actions requires DexJoCo")
        if type(env_rebuild_interval) is not int or env_rebuild_interval < 0:
            raise ValueError("env_rebuild_interval must be a non-negative integer")
        self.env_rebuild_interval = env_rebuild_interval
        control_mode = {"joint": "joint", "eef": "ee"}[policy.info.action_mode]
        self.env_kwargs = {"render_mode": "rgb_array", **self.env_kwargs, "control_mode": control_mode}
        pool = DATA_DIR / "eval_seeds" / f"{policy.info.task_name}.txt"
        self.episode_pool = sorted(map(int, pool.read_text().split()))
        validate_seeds(self.episode_pool, "Episode seed pool")

        if self.skip_intermediate_observations and self.history_start:
            self.physics_kwargs["collect_tactile"] = not set(policy.info.observation_fields).isdisjoint(
                TACTILE_OBSERVATION_KEYS
            )

    def run(self, *, eval_dir: Path, eval_seed: int, episodes_per_seed: int,
            video: bool = False, save_replay: bool = False) -> Generator[dict[str, Any], None, None]:
        from dexmani_sim import EpisodeRejected, resolve_env_class
        from dexmani_sim.envs.lifecycle import open_env

        episode_seeds = self.episode_pool.copy()
        if episodes_per_seed > len(episode_seeds):
            raise ValueError(f"Requested {episodes_per_seed} episodes from a pool of {len(episode_seeds)}")
        random.Random(eval_seed).shuffle(episode_seeds)
        set_seed(eval_seed)
        env_class = resolve_env_class(self.policy.info.task_name)
        env_kwargs = {**self.env_kwargs, "record_video": video, "observation_keys": self.policy.info.observation_fields}
        interval = self.env_rebuild_interval
        with ExitStack() as resources:
            def fresh_env():
                resources.close()
                env = resources.enter_context(open_env(env_class, **env_kwargs))
                validate_control_dt(env.dt, self.policy.info.control_dt_s)
                return env

            for index, episode_seed in enumerate(episode_seeds[:episodes_per_seed]):
                fresh = index == 0 or (interval > 0 and index % interval == 0)
                if fresh:
                    env = fresh_env()
                try:
                    observation, _ = env.reset(seed=episode_seed)
                except EpisodeRejected:
                    if fresh:
                        raise
                    # A reused PhysX scene can reject a layout which settles in a fresh scene.
                    env = fresh_env()
                    observation, _ = env.reset(seed=episode_seed)
                yield self.run_episode(
                    env, observation, eval_seed=eval_seed, index=index, episode_seed=episode_seed, video=video,
                    eval_dir=eval_dir, replay_state={"scene_info": env.scene_info} if save_replay else None,
                )
