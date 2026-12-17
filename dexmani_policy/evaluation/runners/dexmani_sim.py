import random

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.evaluation.evaluator import validate_seeds
from dexmani_policy.evaluation.runners.base import EpisodeRunner


class DexManiSimRunner(EpisodeRunner):
    simulator = "dexmani_sim"
    supported_action_keys = ("action", "action_ee")

    def __init__(self, policy, *, blend_actions=False, **kwargs):
        super().__init__(policy, **kwargs)
        if blend_actions:
            raise ValueError("--blend-actions requires DexJoCo")
        info = policy.info
        control_mode, width = {"joint": ("joint", 19), "eef": ("ee", 21)}[info.action_mode]
        if info.control_action_dim != width:
            raise ValueError(f"DexManiSim {control_mode} expects {width} actions, got {info.control_action_dim}")

        from dexmani_sim import DATA_DIR

        self.env_kwargs = {"render_mode": "rgb_array", **self.env_kwargs, "control_mode": control_mode}
        if "rgb" in info.observation_fields:
            height, width = policy.config["shape_meta"]["rgb"][:2]
            self.env_kwargs.setdefault("camera_height", height)
            self.env_kwargs.setdefault("camera_width", width)
        pool = DATA_DIR / "eval_seeds" / f"{info.task_name}.txt"
        self.episode_pool = sorted(map(int, pool.read_text().split()))
        validate_seeds(self.episode_pool, "Episode seed pool")

        # Contact forces are reset each control period. Only retained observations need them.
        self.physics_kwargs["collect_tactile"] = False

    def episode_plan(self, eval_seeds, episodes_per_seed):
        """Draw disjoint groups from a single finite pool, in the requested order."""
        count = len(eval_seeds) * episodes_per_seed
        if count > len(self.episode_pool):
            raise ValueError(f"Requested {count} distinct scenes from a pool of {len(self.episode_pool)}")
        cfg = self.policy.config
        training = {episode[0] for episode in cfg["training_windows"]["episodes"]}
        validation = {episode[0] for episode in cfg.get("validation_episodes", ())}
        prior = cfg.get("pretraining")
        if prior and prior["task_name"] == cfg["task_name"] and prior["extra_demos"]:
            training.update(prior["extra_episode_ids"])
        pool = self.episode_pool.copy()
        groups = {}
        for seed in eval_seeds:
            random.Random(seed).shuffle(pool)
            groups[seed] = pool[:episodes_per_seed]
            # Filtering the pool per policy would silently break paired comparisons.
            if overlap := training.intersection(groups[seed]):
                raise ValueError(f"DexManiSim evaluation includes training scenes: {sorted(overlap)}")
            if overlap := validation.intersection(groups[seed]):
                raise ValueError(f"DexManiSim evaluation includes validation scenes: {sorted(overlap)}")
            del pool[:episodes_per_seed]
        return groups

    def episodes(self, _, episode_seeds, *, video, save_replay):
        from dexmani_sim import resolve_env_class
        from dexmani_sim.envs.lifecycle import open_env

        from dexmani_policy.evaluation.recording import initial_scene_state

        env_class = resolve_env_class(self.policy.info.task_name)
        env_kwargs = {**self.env_kwargs, "record_video": video, "observation_keys": self.policy.info.observation_fields}
        for episode_seed in episode_seeds:
            # PhysX settling can depend on the previous rollout even when reset succeeds.
            with open_env(env_class, **env_kwargs) as env:
                validate_control_dt(env.dt, self.policy.info.control_dt_s)
                observation, _ = env.reset(seed=episode_seed)
                state = None
                if save_replay:
                    state = {"scene_info": env.scene_info, "initial_state": initial_scene_state(env)}
                yield episode_seed, env, observation, state
