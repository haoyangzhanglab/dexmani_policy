import os
from collections.abc import Generator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from dexmani_policy.common.config import validate_control_dt
from dexmani_policy.common.pytorch_util import set_seed
from dexmani_policy.env_runner.base import EpisodeRunner
from dexmani_policy.evaluation.seeds import sample_episode_seeds


class SimRunner(EpisodeRunner):
    simulator = "dexmani_sim"
    supported_action_keys = ("action", "action_ee")

    def __init__(self, policy, *, env_rebuild_interval=25, blend_actions=False, **kwargs):
        super().__init__(policy, **kwargs)
        if blend_actions:
            raise ValueError("--blend-actions requires DexJoCo")
        if type(env_rebuild_interval) is not int or env_rebuild_interval < 0:
            raise ValueError("env_rebuild_interval must be a non-negative integer")
        self.env_rebuild_interval = env_rebuild_interval
        control_mode = {"joint": "joint", "eef": "ee"}[policy.info.action_mode]
        self.env_kwargs = {"render_mode": "rgb_array", **self.env_kwargs, "control_mode": control_mode}
        if self.env_kwargs["render_mode"] == "human" and not os.environ.get("DISPLAY"):
            raise RuntimeError("Viewer requires an X11/XWayland DISPLAY")
        if self.skip_intermediate_observations and self.history_start:
            from dexmani_sim import TACTILE_OBSERVATION_KEYS

            self.physics_kwargs["collect_tactile"] = not set(policy.info.observation_fields).isdisjoint(
                TACTILE_OBSERVATION_KEYS
            )

    def run(self, *, eval_dir: Path, eval_seed: int, episodes_per_seed: int,
            video: bool = False, save_replay: bool = False) -> Generator[dict[str, Any], None, None]:
        from dexmani_sim import DATA_DIR, EpisodeRejected, resolve_env_class
        from dexmani_sim.envs.lifecycle import open_env

        pool_path = DATA_DIR / "eval_seeds" / f"{self.policy.info.task_name}.txt"
        pool = [int(value) for value in pool_path.read_text().split()]
        episode_seeds = sample_episode_seeds(pool, eval_seed, episodes_per_seed)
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

            for index, episode_seed in enumerate(episode_seeds):
                fresh = index == 0 or (interval > 0 and index % interval == 0)
                if fresh:
                    env = fresh_env()
                rejection = None
                try:
                    observation, _ = env.reset(seed=episode_seed)
                except EpisodeRejected as exc:
                    if fresh:
                        raise
                    # A reused PhysX scene can reject a layout which settles in a fresh scene.
                    rejection = str(exc)
                    env = fresh_env()
                    observation, _ = env.reset(seed=episode_seed)
                result = self.run_episode(
                    env, observation, eval_seed=eval_seed, index=index, episode_seed=episode_seed, video=video,
                    eval_dir=eval_dir, replay_state={"scene_info": env.scene_info} if save_replay else None,
                )
                if rejection is not None:
                    result["reset_rebuilt_after"] = rejection
                yield result
