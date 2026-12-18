"""Select evaluation episodes and aggregate seed-level success rates."""

import tempfile
from collections.abc import Sequence
from pathlib import Path
from statistics import mean, stdev
from time import strftime
from typing import Any

from dexmani_policy.common.io import write_json
from dexmani_policy.common.runtime import torch_precision
from dexmani_policy.common.validation import positive_int

DEFAULT_EVAL_SEEDS = (0, 1, 2)
DEFAULT_EPISODES_PER_SEED = 50


def validate_seeds(seeds: Sequence[int], name: str) -> None:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"{name} must contain at least one seed and no duplicates")
    if any(not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError(f"{name} must lie in [0, 2**32)")


def episode_statistics(episodes):
    steps = [row["steps"] for row in episodes if row["success"]]
    return {
        "avg_steps": sum(steps) / len(steps) if steps else None,
        "n_success": len(steps),
        "n_episodes": len(episodes),
    }


def summarize_seed_results(seed_results):
    rates = [seed["statistics"]["success_rate"] for seed in seed_results]
    # Pool episode counts and step lengths, but give every seed equal weight for success.
    episodes = [ep for seed in seed_results for ep in seed["episodes"]]
    return {
        "success_rate_mean": mean(rates),
        "success_rate_std": stdev(rates) if len(rates) > 1 else None,
        "n_seeds": len(rates),
        **episode_statistics(episodes),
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


def experiment_config(cfg):
    """Keep the training settings used by --by and cross-seed comparisons, independent of the run directory."""
    # The actual execution length, including CLI overrides, is recorded in protocol.action_steps.
    saved = {k: v for k, v in cfg.items() if k not in {"workspace", "zarr_path", "env_runner", "action_steps_by_task"}}
    runtime = {"device", "log_interval_steps", "save_interval_steps"}
    saved["training"] = {k: v for k, v in cfg["training"].items() if k not in runtime}
    saved["dataloader"] = {k: cfg["dataloader"][k] for k in ("batch_size", "shuffle", "drop_last")}
    if not cfg["training"]["use_ema"]:
        saved.pop("ema", None)
    return saved


def build_eval_protocol(runner):
    """Record the settings used by this rollout, including inference overrides."""
    import torch

    info = runner.policy.info
    cfg = runner.policy.config
    protocol = {
        "simulator": runner.simulator, "task_name": info.task_name, "action_key": cfg["action_key"],
        "control_dt_s": info.control_dt_s, "action_steps": runner.action_steps,
        "inference_steps": info.inference_steps, "compile_mode": info.compile_mode,
        "skip_intermediate_observations": runner.skip_intermediate_observations,
        "deterministic_cudnn": torch.backends.cudnn.deterministic,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "env_kwargs": runner.env_kwargs,
    }
    if info.sampler is not None:
        protocol.update(sampler=info.sampler, timestep_spacing=info.timestep_spacing)
    if info.inference_init is not None:
        protocol["inference_init"] = info.inference_init
    if runner.simulator == "dexmani_sim":
        protocol["env_rebuild_interval"] = 1
    else:
        protocol["train_group"] = cfg["train_group"]
        protocol["blend_actions"] = runner.action_blender is not None
    return protocol


@torch_precision(enabled=True, benchmark=False, deterministic=True, allow_tf32=True)
def evaluate_policy(
    run_dir: str | Path, *, checkpoint: str | Path = "checkpoints/latest.pt", weights: str | None = None,
    eval_seeds: Sequence[int] = DEFAULT_EVAL_SEEDS, episodes_per_seed: int = DEFAULT_EPISODES_PER_SEED,
    inference_steps: int | None = None, sampler: str | None = None, timestep_spacing: str | None = None,
    inference_init: str | None = None, compile_mode: str | None = None,
    action_steps: int | None = None, device="cuda:0", blend_actions: bool = False,
    video: bool = False, save_replay: bool = False, output_dir: str | Path | None = None,
    skip_intermediate_observations: bool | None = None,
) -> tuple[dict[str, Any], Path]:
    from hydra.utils import get_class

    from dexmani_policy.deployment import load_policy

    validate_seeds(eval_seeds, "eval_seeds")
    positive_int(episodes_per_seed, "episodes_per_seed")
    if skip_intermediate_observations is None:
        skip_intermediate_observations = not video
    if skip_intermediate_observations and video:
        raise ValueError("--skip-intermediate-observations requires video=False")

    run_dir = Path(run_dir).expanduser().resolve()
    policy = load_policy(
        run_dir / Path(checkpoint).expanduser(), weights=weights, inference_steps=inference_steps,
        sampler=sampler, timestep_spacing=timestep_spacing, inference_init=inference_init,
        action_steps=action_steps, compile_mode=compile_mode, device=device,
    )
    checkpoint = Path(policy.info.checkpoint_path)
    env = policy.config["env_runner"].copy()
    runner_class = get_class(env.pop("_target_"))
    runner = runner_class(
        policy, **env, blend_actions=blend_actions,
        skip_intermediate_observations=skip_intermediate_observations,
    )
    groups = runner.episode_plan(eval_seeds, episodes_per_seed)
    record: dict[str, Any] = {
        "config": experiment_config(policy.config),
        "checkpoint": str(checkpoint.relative_to(run_dir) if checkpoint.is_relative_to(run_dir) else checkpoint),
        "global_step": policy.global_step,
        "weights": policy.info.weights,
        "protocol": build_eval_protocol(runner),
        "seed_results": [],
    }
    directory = create_eval_directory(run_dir / "eval", output_dir)
    path = directory / "result_details.json"
    results = record["seed_results"]
    for eval_seed, episode_seeds in groups.items():
        episodes: list[dict] = []
        group = {"eval_seed": eval_seed, "episodes": episodes}
        results.append(group)
        try:
            episodes.extend(runner.run(
                eval_dir=directory, eval_seed=eval_seed, episode_seeds=episode_seeds,
                video=video, save_replay=save_replay,
            ))
            stats = group["statistics"] = episode_statistics(episodes)
            stats["success_rate"] = stats["n_success"] / stats["n_episodes"]
            if len(results) == len(groups):
                record["statistics"] = summarize_seed_results(results)
        finally:
            # On interruption, keep completed episodes without publishing aggregate statistics.
            if episodes:
                write_json(path, record)
        print(f"Seed {eval_seed}: {stats['n_success']}/{len(episodes)} successful ({stats['success_rate']:.2%})",
              flush=True)

    stats = record["statistics"]
    if stats["n_seeds"] > 1:
        print(f"Overall: {stats['n_success']}/{stats['n_episodes']} successful ({stats['success_rate_mean']:.2%})")
    print(path)
    return record, path
