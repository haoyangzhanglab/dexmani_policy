import os
import tempfile
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from time import strftime
from typing import Any, cast

import torch
from hydra.utils import get_class

from dexmani_policy.common.checkpoint import load_checkpoint
from dexmani_policy.common.config import positive_int
from dexmani_policy.common.image_util import rgb_preprocessing_kwargs
from dexmani_policy.common.io_util import write_json
from dexmani_policy.deployment import restore_policy, select_inference_weights
from dexmani_policy.env_runner.dexjoco_runner import DexJoCoRunner
from dexmani_policy.env_runner.sim_runner import SimRunner
from dexmani_policy.evaluation.metrics import summarize_episodes, summarize_seed_results
from dexmani_policy.evaluation.seeds import (
    EVAL_GROUP_SIZE,
    group_episode_seeds,
    validate_seeds,
)


def build_runner(cfg, agent, *, action_steps, skip_intermediate_observations,
                 randomize: bool | None, env_rebuild_interval) -> SimRunner | DexJoCoRunner:
    options = dict(cfg["env_runner"])
    runner_class = get_class(options.pop("_target_"))
    env_kwargs = options.get("env_kwargs") or {}
    action_key = cfg["action_key"]
    if issubclass(runner_class, DexJoCoRunner):
        if action_key != "action_rotvec":
            raise ValueError("DexJoCo requires action_key='action_rotvec'")
        options["env_kwargs"] = {**env_kwargs, "randomize": bool(randomize), "randomize_dynamics": False}
        options["data_processing"] = cfg["data_processing"]
    elif issubclass(runner_class, SimRunner):
        if action_key not in {"action", "action_ee"}:
            raise ValueError("DexManiSim requires action_key='action' or 'action_ee'")
        if randomize is not None:
            raise ValueError("--randomize/--no-randomize requires DexJoCo")
        options["env_kwargs"] = {**env_kwargs, "control_mode": "ee" if action_key == "action_ee" else "joint"}
    else:
        raise TypeError(f"Unsupported simulator runner in checkpoint: {runner_class.__name__}")
    if env_rebuild_interval is not None:
        options["env_rebuild_interval"] = env_rebuild_interval
    if skip_intermediate_observations is not None:
        options["skip_intermediate_observations"] = skip_intermediate_observations
    return cast(type[SimRunner | DexJoCoRunner], runner_class)(
        **options, task_name=cfg["task_name"], agent=agent, action_steps=action_steps,
        control_dt_s=cfg["control_dt_s"],
        rgb_preprocessing=rgb_preprocessing_kwargs(cfg["dataset"]) if "rgb" in agent.normalization_dims else {},
    )


def create_run_directory(root: Path, directory: str | Path | None = None) -> Path:
    if directory is None:
        root.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=strftime("%Y%m%d_%H%M%S_"), dir=root))
    path = Path(directory).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {path}")
    return path


def evaluate_policy(
    run_dir: str | Path, *, checkpoint: str | Path = "checkpoints/latest.pt", weights: str | None = None,
    eval_seeds: Sequence[int] = (0, 1, 2), episodes_per_seed: int = EVAL_GROUP_SIZE,
    inference_steps: int | None = None, action_steps: int | None = None, device: str | torch.device = "cuda:0",
    video: bool = False, save_replay: bool = False, output_dir: str | Path | None = None,
    skip_intermediate_observations: bool | None = None, env_rebuild_interval: int | None = None,
    randomize: bool | None = None,
) -> tuple[dict[str, Any], Path]:
    eval_seeds = list(eval_seeds)
    validate_seeds(eval_seeds, "eval_seeds")
    positive_int(episodes_per_seed, "episodes_per_seed")
    run_dir = Path(run_dir).expanduser().resolve()
    checkpoint = (run_dir / Path(checkpoint).expanduser()).resolve()
    loaded = load_checkpoint(checkpoint)
    cfg = loaded.effective_config
    weights, state_dict = select_inference_weights(loaded, weights=weights)
    global_step = loaded.global_step
    del loaded
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("highest")
    agent = restore_policy(cfg, state_dict, device, inference_steps=inference_steps)
    del state_dict
    runner = build_runner(
        cfg, agent, action_steps=action_steps,
        skip_intermediate_observations=skip_intermediate_observations,
        randomize=randomize, env_rebuild_interval=env_rebuild_interval,
    )
    protocol = {
        "simulator": runner.simulator, "task_name": runner.task_name, "action_key": cfg["action_key"],
        "control_dt_s": runner.control_dt_s, "inference_steps": agent.action_decoder.num_inference_steps,
        "action_steps": runner.action_steps,
        "env_kwargs": runner.env_kwargs,
    }
    record: dict[str, Any] = {
        "checkpoint": str(checkpoint.relative_to(run_dir) if checkpoint.is_relative_to(run_dir) else checkpoint),
        "global_step": global_step,
        "weights": weights,
        "protocol": protocol,
        "seed_results": [],
    }
    if isinstance(runner, SimRunner):
        groups = group_episode_seeds(runner.load_seed_pool(runner.task_name), eval_seeds, episodes_per_seed)
        if runner.env_kwargs["render_mode"] == "human" and not os.environ.get("DISPLAY"):
            raise RuntimeError("Viewer requires an X11/XWayland DISPLAY")
        protocol.update(env_rebuild_interval=runner.env_rebuild_interval,
                        skip_intermediate_observations=runner.skip_intermediate_observations)
    else:
        protocol["train_group"] = cfg["train_group"]

    directory = create_run_directory(run_dir / "eval", output_dir)
    path = directory / "result_details.json"
    for eval_seed in eval_seeds:
        if isinstance(runner, DexJoCoRunner):
            results = runner.run(eval_seed=eval_seed, episodes_per_seed=episodes_per_seed,
                                 video=video, save_replay=save_replay, eval_dir=directory)
        else:
            results = runner.run(eval_seed=eval_seed, episode_seeds=groups[eval_seed],
                                 video=video, save_replay=save_replay, eval_dir=directory)
        episodes: list[dict[str, Any]] = []
        group = {"eval_seed": eval_seed, "episodes": episodes}
        record["seed_results"].append(group)
        try:
            with closing(results):
                episodes.extend(results)
            count = len(episodes)
            if count != episodes_per_seed:
                raise RuntimeError(f"Eval seed {eval_seed} produced {count} episodes, expected {episodes_per_seed}")
            stats = group["statistics"] = summarize_episodes(episodes)
            if eval_seed == eval_seeds[-1]:
                record["statistics"] = summarize_seed_results(record["seed_results"])
        finally:
            if episodes:
                write_json(path, record)
        print(f"Seed {eval_seed}: {stats['n_success']}/{count} successful ({stats['success_rate']:.2%})", flush=True)

    stats = record["statistics"]
    std = stats["success_rate_std"]
    spread = f" ± {std:.2%} ({stats['n_seeds']} seeds)" if std is not None else " (one seed, sample std undefined)"
    print(f"Seed success rate: {stats['success_rate_mean']:.2%}{spread}\n{path}")
    return record, path
