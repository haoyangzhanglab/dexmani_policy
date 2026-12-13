import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from time import strftime
from typing import Any

import torch
from hydra.utils import get_class

from dexmani_policy.common.config import positive_int
from dexmani_policy.common.io_util import write_json
from dexmani_policy.deployment import restore_policy
from dexmani_policy.env_runner.dexjoco_runner import DexJoCoRunner
from dexmani_policy.env_runner.sim_runner import SimRunner
from dexmani_policy.evaluation.metrics import summarize_episodes, summarize_seed_results
from dexmani_policy.evaluation.seeds import (
    DEFAULT_EPISODES_PER_SEED,
    DEFAULT_EVAL_SEEDS,
    validate_seeds,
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
    eval_seeds: Sequence[int] = DEFAULT_EVAL_SEEDS, episodes_per_seed: int = DEFAULT_EPISODES_PER_SEED,
    inference_steps: int | None = None, action_steps: int | None = None, device: str | torch.device = "cuda:0",
    blend_actions: bool = False, deterministic_cudnn: bool = False,
    video: bool = False, save_replay: bool = False, output_dir: str | Path | None = None,
    skip_intermediate_observations: bool | None = None, env_rebuild_interval: int | None = None,
) -> tuple[dict[str, Any], Path]:
    validate_seeds(eval_seeds, "eval_seeds")
    positive_int(episodes_per_seed, "episodes_per_seed")
    run_dir = Path(run_dir).expanduser().resolve()
    torch.backends.cudnn.deterministic = deterministic_cudnn
    torch.backends.cudnn.benchmark = not deterministic_cudnn
    torch.set_float32_matmul_precision("highest")
    policy, cfg, global_step = restore_policy(
        run_dir / Path(checkpoint).expanduser(), weights=weights, inference_steps=inference_steps, device=device,
    )
    checkpoint = Path(policy.info.checkpoint_path)
    options = dict(cfg["env_runner"], action_steps=action_steps, blend_actions=blend_actions)
    runner_class = get_class(options.pop("_target_"))
    if not issubclass(runner_class, (SimRunner, DexJoCoRunner)):
        raise TypeError(f"Unsupported simulator runner: {runner_class.__name__}")
    if env_rebuild_interval is not None:
        options["env_rebuild_interval"] = env_rebuild_interval
    if skip_intermediate_observations is not None:
        options["skip_intermediate_observations"] = skip_intermediate_observations
    runner = runner_class(policy, **options)
    if runner.skip_intermediate_observations and video:
        raise ValueError("--skip-intermediate-observations requires video=False")
    protocol = {
        "simulator": runner.simulator, "task_name": policy.info.task_name, "action_key": cfg["action_key"],
        "control_dt_s": policy.info.control_dt_s, "inference_steps": policy.info.inference_steps,
        "action_steps": runner.action_steps,
        "skip_intermediate_observations": runner.skip_intermediate_observations,
        "deterministic_cudnn": deterministic_cudnn,
        "env_kwargs": runner.env_kwargs,
    }
    if isinstance(runner, SimRunner):
        if runner.env_kwargs["render_mode"] == "human" and not os.environ.get("DISPLAY"):
            raise RuntimeError("Viewer requires an X11/XWayland DISPLAY")
        protocol["env_rebuild_interval"] = runner.env_rebuild_interval
    else:
        protocol["train_group"] = cfg["train_group"]
        protocol["blend_actions"] = blend_actions

    record: dict[str, Any] = {
        "checkpoint": str(checkpoint.relative_to(run_dir) if checkpoint.is_relative_to(run_dir) else checkpoint),
        "global_step": global_step,
        "weights": policy.info.weights,
        "protocol": protocol,
        "seed_results": [],
    }
    directory = create_run_directory(run_dir / "eval", output_dir)
    path = directory / "result_details.json"
    for eval_seed in eval_seeds:
        episodes: list[dict[str, Any]] = []
        seed_result = {"eval_seed": eval_seed, "episodes": episodes}
        record["seed_results"].append(seed_result)
        try:
            episodes.extend(runner.run(
                eval_dir=directory, eval_seed=eval_seed, episodes_per_seed=episodes_per_seed,
                video=video, save_replay=save_replay,
            ))
            stats = seed_result["statistics"] = summarize_episodes(episodes)
            if eval_seed == eval_seeds[-1]:
                record["statistics"] = summarize_seed_results(record["seed_results"])
        finally:
            if episodes:
                write_json(path, record)
        print(f"Seed {eval_seed}: {stats['n_success']}/{len(episodes)} successful ({stats['success_rate']:.2%})", flush=True)

    stats = record["statistics"]
    std = stats["success_rate_std"]
    spread = f" ± {std:.2%} ({stats['n_seeds']} seeds)" if std is not None else " (one seed, sample std undefined)"
    print(f"Seed success rate: {stats['success_rate_mean']:.2%}{spread}\n{path}")
    return record, path
