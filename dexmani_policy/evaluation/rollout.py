import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from time import strftime
from typing import Any

import torch
from hydra.utils import get_class

from dexmani_policy.common.checkpoint import load_checkpoint
from dexmani_policy.common.config import positive_int
from dexmani_policy.common.image_util import rgb_preprocessing_kwargs
from dexmani_policy.common.io_util import cleanup_on_exit, write_json
from dexmani_policy.deployment import restore_policy, select_inference_weights
from dexmani_policy.env_runner.dexjoco_runner import DexJoCoRunner
from dexmani_policy.env_runner.sim_runner import SimRunner
from dexmani_policy.evaluation.metrics import summarize_episodes, summarize_seed_results
from dexmani_policy.evaluation.seeds import (
    EVAL_GROUP_SIZE,
    EVAL_POOL_SHUFFLE_SEED,
    group_episode_seeds,
    validate_seeds,
)


def build_runner(cfg, agent, *, inference_steps, action_steps, skip_intermediate_observations,
                 randomize: bool | None, env_rebuild_interval) -> SimRunner | DexJoCoRunner:
    options = dict(cfg["env_runner"])
    runner_class = get_class(options.pop("_target_"))
    if issubclass(runner_class, DexJoCoRunner):
        if cfg["action_key"] != "action_rotvec":
            raise ValueError("DexJoCo requires action_key='action_rotvec'")
        env_kwargs = options.get("env_kwargs") or {}
        options["env_kwargs"] = {**env_kwargs, "randomize": bool(randomize), "randomize_dynamics": False}
        options["data_processing"] = cfg["data_processing"]
    elif issubclass(runner_class, SimRunner):
        if cfg["action_key"] == "action_rotvec":
            raise ValueError("DexManiSim does not support action_key='action_rotvec'")
        if randomize is not None:
            raise ValueError("--randomize/--no-randomize requires DexJoCo")
    else:
        raise TypeError(f"Unsupported simulator runner in checkpoint: {runner_class.__name__}")
    if env_rebuild_interval is not None:
        options["env_rebuild_interval"] = env_rebuild_interval
    if skip_intermediate_observations is not None:
        options["skip_intermediate_observations"] = skip_intermediate_observations
    return runner_class(
        **options, agent=agent, inference_steps=inference_steps, action_steps=action_steps, control_dt_s=cfg["control_dt_s"],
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
    run_dir: str | Path, *, checkpoint: str | Path = "checkpoints/latest.pt", weights: str = "ema",
    eval_seeds: Sequence[int] = (0, 1, 2), episodes_per_seed: int = 50,
    inference_steps: int | None = None, action_steps: int | None = None, device: str | torch.device = "cuda:0",
    video: bool = False, output_dir: str | Path | None = None,
    skip_intermediate_observations: bool | None = None, env_rebuild_interval: int | None = None,
    randomize: bool | None = None,
) -> tuple[dict[str, Any], Path]:
    eval_seeds = list(eval_seeds)
    validate_seeds(eval_seeds, "eval_seeds")
    positive_int(episodes_per_seed, "episodes_per_seed")
    run_dir = Path(run_dir).expanduser().resolve()
    if not run_dir.is_dir():
        raise NotADirectoryError(run_dir)
    checkpoint = (run_dir / Path(checkpoint).expanduser()).resolve(strict=True)
    loaded = load_checkpoint(checkpoint)
    cfg = loaded.effective_config
    weights, inference_steps, state_dict = select_inference_weights(
        loaded, weights=weights, inference_steps=inference_steps,
    )
    global_step = loaded.global_step
    del loaded
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("highest")
    agent = restore_policy(cfg, state_dict, device)
    del state_dict
    runner = build_runner(
        cfg, agent, inference_steps=inference_steps, action_steps=action_steps,
        skip_intermediate_observations=skip_intermediate_observations,
        randomize=randomize, env_rebuild_interval=env_rebuild_interval,
    )
    record: dict[str, Any] = {
        "schema_version": 2,
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint.relative_to(run_dir) if checkpoint.is_relative_to(run_dir) else checkpoint),
        "global_step": global_step,
        "weights": weights,
        "protocol": {
            "eval_seeds": eval_seeds, "episodes_per_seed": episodes_per_seed,
            "runner": cfg["env_runner"]["_target_"], "task_name": runner.task_name, "action_key": cfg["action_key"],
            "control_dt_s": runner.control_dt_s, "inference_steps": inference_steps, "action_steps": runner.action_steps,
            "sensor_modalities": runner.sensor_modalities, "rgb_preprocessing": runner.rgb_preprocessing,
            "env_kwargs": runner.env_kwargs, "env_rebuild_interval": runner.env_rebuild_interval,
            "skip_intermediate_observations": runner.skip_intermediate_observations,
            "device": str(device), "video": video, **agent.inference_metadata,
        },
        "seed_results": [], "statistics": None, "completed": False,
    }
    if isinstance(runner, SimRunner):
        groups = group_episode_seeds(runner.load_seed_pool(runner.task_name), eval_seeds, episodes_per_seed)
        if runner.env_kwargs["render_mode"] == "human" and not os.environ.get("DISPLAY"):
            raise RuntimeError("Viewer requires an X11/XWayland DISPLAY")
        record["protocol"].update(eval_pool_shuffle_seed=EVAL_POOL_SHUFFLE_SEED, eval_group_size=EVAL_GROUP_SIZE)

    directory = create_run_directory(run_dir / "eval", output_dir)
    path = directory / "result_details.json"
    write_json(path, record)
    for eval_seed in eval_seeds:
        group: dict[str, Any] = {"eval_seed": eval_seed, "episodes": [], "statistics": None}
        record["seed_results"].append(group)
        video_directory = directory / "videos" / f"seed_{eval_seed}" if video else None
        if isinstance(runner, DexJoCoRunner):
            results = runner.run(eval_seed=eval_seed, episodes_per_seed=episodes_per_seed, video_save_dir=video_directory)
        else:
            results = runner.run(eval_seed=eval_seed, episode_seeds=groups[eval_seed], video_save_dir=video_directory)
        with cleanup_on_exit(results.close):
            for episode in results:
                if isinstance(runner, DexJoCoRunner) and "dexjoco" not in record:
                    record["dexjoco"] = {**runner.benchmark, "train_group": cfg["training_data"]["train_group"]}
                if episode.get("video") is not None:
                    episode["video"] = os.path.relpath(episode["video"], directory)
                group["episodes"].append(episode)
                group["statistics"] = summarize_episodes(group["episodes"])
                write_json(path, record)
        count = len(group["episodes"])
        if count != episodes_per_seed:
            raise RuntimeError(f"Eval seed {eval_seed} produced {count} episodes, expected {episodes_per_seed}")
        stats = group["statistics"]
        print(f"Seed {eval_seed}: {stats['n_success']}/{count} successful ({stats['success_rate']:.2%})", flush=True)

    stats = summarize_seed_results(record["seed_results"])
    record.update(statistics=stats, completed=True)
    write_json(path, record)
    std = stats["success_rate_std"]
    spread = f" ± {std:.2%} ({stats['n_seeds']} seeds)" if std is not None else " (one seed, sample std undefined)"
    print(f"Seed success rate: {stats['success_rate_mean']:.2%}{spread}\n{path}")
    return record, path
