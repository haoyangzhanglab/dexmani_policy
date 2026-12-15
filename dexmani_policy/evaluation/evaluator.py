"""Select evaluation episodes and aggregate seed-level success rates."""

import tempfile
from collections.abc import Sequence
from pathlib import Path
from statistics import mean, stdev
from time import strftime
from typing import Any

from dexmani_policy.common.io import write_json
from dexmani_policy.common.validation import positive_int

DEFAULT_EVAL_SEEDS = (0, 1, 2)
DEFAULT_EPISODES_PER_SEED = 50


def validate_seeds(seeds: Sequence[int], name: str) -> None:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"{name} must contain at least one seed and no duplicates")
    if any(not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError(f"{name} must lie in [0, 2**32)")


def summarize_episodes(episodes):
    count = len(episodes)
    steps = [row["steps"] for row in episodes if row["success"]]
    return {
        "success_rate": len(steps) / count,
        "avg_steps": sum(steps) / len(steps) if steps else None,
        "avg_steps_all": sum(row["total_steps"] for row in episodes) / count,
        "n_success": len(steps),
        "n_episodes": count,
    }


def summarize_seed_results(seed_results):
    rates = [seed["statistics"]["success_rate"] for seed in seed_results]
    # Pool episode counts and step lengths, but give every seed equal weight for success.
    totals = summarize_episodes([ep for seed in seed_results for ep in seed["episodes"]])
    del totals["success_rate"]
    return {
        "success_rate_mean": mean(rates),
        "success_rate_std": stdev(rates) if len(rates) > 1 else None,
        "n_seeds": len(rates),
        **totals,
    }


def create_eval_directory(root: Path, directory: str | Path | None = None) -> Path:
    if directory is None:
        root.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=strftime("%Y%m%d_%H%M%S_"), dir=root))
    path = Path(directory).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {path}")
    return path


def build_eval_protocol(runner, *, deterministic_cudnn):
    """Record the settings used by this rollout, including inference overrides."""
    info = runner.policy.info
    cfg = runner.policy.config
    protocol = {
        "simulator": runner.simulator, "task_name": info.task_name, "action_key": cfg["action_key"],
        "control_dt_s": info.control_dt_s, "inference_steps": info.inference_steps,
        "action_steps": runner.action_steps,
        "skip_intermediate_observations": runner.skip_intermediate_observations,
        "deterministic_cudnn": deterministic_cudnn,
        "env_kwargs": runner.env_kwargs,
    }
    if info.sampler is not None:
        protocol["sampler"] = info.sampler
    if runner.simulator == "dexmani_sim":
        protocol["env_rebuild_interval"] = runner.env_rebuild_interval
    else:
        protocol["train_group"] = cfg["train_group"]
        protocol["blend_actions"] = runner.action_blender is not None
    return protocol


def evaluate_seed(eval_seed, episodes, record, path, *, final):
    """Consume the runner's episode stream and keep completed episodes on interruption."""
    completed = []
    result = {"eval_seed": eval_seed, "episodes": completed}
    record["seed_results"].append(result)
    try:
        completed.extend(episodes)
        stats = result["statistics"] = summarize_episodes(completed)
        if final:
            record["statistics"] = summarize_seed_results(record["seed_results"])
    finally:
        if completed:
            write_json(path, record)
    print(
        f"Seed {eval_seed}: {stats['n_success']}/{len(completed)} successful ({stats['success_rate']:.2%})",
        flush=True,
    )


def evaluate_policy(
    run_dir: str | Path, *, checkpoint: str | Path = "checkpoints/latest.pt", weights: str | None = None,
    eval_seeds: Sequence[int] = DEFAULT_EVAL_SEEDS, episodes_per_seed: int = DEFAULT_EPISODES_PER_SEED,
    inference_steps: int | None = None, sampler: str | None = None, action_steps: int | None = None, device="cuda:0",
    blend_actions: bool = False, deterministic_cudnn: bool = False,
    video: bool = False, save_replay: bool = False, output_dir: str | Path | None = None,
    skip_intermediate_observations: bool | None = None, env_rebuild_interval: int | None = None,
) -> tuple[dict[str, Any], Path]:
    import torch
    from hydra.utils import get_class

    from dexmani_policy.deployment import load_policy

    validate_seeds(eval_seeds, "eval_seeds")
    positive_int(episodes_per_seed, "episodes_per_seed")
    run_dir = Path(run_dir).expanduser().resolve()
    torch.backends.cudnn.deterministic = deterministic_cudnn
    torch.backends.cudnn.benchmark = not deterministic_cudnn
    torch.set_float32_matmul_precision("highest")
    policy = load_policy(
        run_dir / Path(checkpoint).expanduser(), weights=weights, inference_steps=inference_steps,
        sampler=sampler, device=device,
    )
    checkpoint = Path(policy.info.checkpoint_path)
    options = dict(policy.config["env_runner"], action_steps=action_steps, blend_actions=blend_actions)
    runner_class = get_class(options.pop("_target_"))
    if env_rebuild_interval is not None:
        options["env_rebuild_interval"] = env_rebuild_interval
    if skip_intermediate_observations is not None:
        options["skip_intermediate_observations"] = skip_intermediate_observations
    runner = runner_class(policy, **options)
    if runner.skip_intermediate_observations and video:
        raise ValueError("--skip-intermediate-observations requires video=False")

    record: dict[str, Any] = {
        "checkpoint": str(checkpoint.relative_to(run_dir) if checkpoint.is_relative_to(run_dir) else checkpoint),
        "global_step": policy.global_step,
        "weights": policy.info.weights,
        "protocol": build_eval_protocol(runner, deterministic_cudnn=deterministic_cudnn),
        "seed_results": [],
    }
    directory = create_eval_directory(run_dir / "eval", output_dir)
    path = directory / "result_details.json"
    for eval_seed in eval_seeds:
        episodes = runner.run(
            eval_dir=directory, eval_seed=eval_seed, episodes_per_seed=episodes_per_seed,
            video=video, save_replay=save_replay,
        )
        evaluate_seed(eval_seed, episodes, record, path, final=eval_seed == eval_seeds[-1])

    stats = record["statistics"]
    if stats["n_seeds"] > 1:
        print(f"Seed success rate: {stats['success_rate_mean']:.2%} ± {stats['success_rate_std']:.2%}")
    print(path)
    return record, path
