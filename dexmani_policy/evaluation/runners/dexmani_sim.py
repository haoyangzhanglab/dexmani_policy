import random

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.evaluation.evaluator import validate_seeds
from dexmani_policy.evaluation.recording import initial_scene_state
from dexmani_policy.evaluation.runners.base import EpisodeRunner


class DexManiSimRunner(EpisodeRunner):
    simulator = "dexmani_sim"

    def __init__(self, policy, *, blend_actions=False, **kwargs):
        super().__init__(policy, **kwargs)
        if blend_actions:
            raise ValueError("--blend-actions requires DexJoCo")
        info = policy.info
        control_mode, width = {"joint": ("joint", 19), "eef": ("ee", 21)}[info.action_mode]
        if info.control_action_dim != width:
            raise ValueError(f"DexManiSim {control_mode} expects {width} actions, got {info.control_action_dim}")

        self.env_kwargs.setdefault("render_mode", "rgb_array")
        self.env_kwargs["control_mode"] = control_mode
        if "rgb" in info.observation_fields:
            height, width = policy.observation_shapes["rgb"][:2]
            self.env_kwargs.setdefault("camera_height", height)
            self.env_kwargs.setdefault("camera_width", width)

    def episode_plan(self, eval_seeds, episodes_per_seed):
        """Draw disjoint groups from a single finite pool, in the requested order."""
        from dexmani_sim import DATA_DIR

        path = DATA_DIR / "eval_seeds" / f"{self.policy.info.task_name}.txt"
        pool = sorted(map(int, path.read_text().split()))
        validate_seeds(pool, "Episode seed pool")
        count = len(eval_seeds) * episodes_per_seed
        if count > len(pool):
            raise ValueError(f"Requested {count} distinct scenes from a pool of {len(pool)}")
        cfg = self.policy.config
        excluded = {episode[0] for episode in cfg["training_windows"]["episodes"]}
        excluded.update(cfg["validation_ids"])
        groups = {}
        for seed in eval_seeds:
            random.Random(seed).shuffle(pool)
            groups[seed] = pool[:episodes_per_seed]
            # Filtering the pool per policy would silently break paired comparisons.
            if overlap := excluded.intersection(groups[seed]):
                raise ValueError(f"DexManiSim evaluation includes training or held-out scenes: {sorted(overlap)}")
            del pool[:episodes_per_seed]
        return groups

    def episodes(self, _, episode_seeds):
        from dexmani_sim import resolve_env_class
        from dexmani_sim.envs.lifecycle import open_env

        info = self.policy.info
        env_class = resolve_env_class(info.task_name)
        env_kwargs = {**self.env_kwargs, "record_video": self.video, "observation_keys": info.observation_fields}
        for episode_seed in episode_seeds:
            # PhysX settling can depend on the previous rollout even when reset succeeds.
            with open_env(env_class, **env_kwargs) as env:
                validate_control_dt(env.dt, info.control_dt_s)
                observation, _ = env.reset(seed=episode_seed)
                state = None
                if self.save_replay:
                    state = {"scene_info": env.scene_info, "initial_state": initial_scene_state(env)}
                yield episode_seed, env, observation, state
