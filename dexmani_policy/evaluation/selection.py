import os
from pathlib import Path

import numpy as np

from dexmani_policy.common.checkpoint import load_checkpoint
from dexmani_policy.common.io_util import write_json
from dexmani_policy.deployment import select_inference_weights
from dexmani_policy.evaluation.rollout import (
    create_run_directory,
    evaluate_policy,
    resolve_rollout_options,
)
from dexmani_policy.evaluation.seeds import episode_seeds


def candidate_score(candidate):
    stats = candidate["statistics"]
    steps = stats["avg_steps"]
    return (stats["success_rate"], -(steps if steps is not None else float("inf")), candidate["global_step"])


def _policy_architecture(agent: dict) -> dict:
    # Rollout supplies the resolved inference budget. The remaining exclusions
    # control training batches, gradients, training-time sampling, or losses.
    excluded = {
        "num_inference_steps", "action_repeat", "freeze_visual", "training_shuffle", "fps_random_config",
        "time_sample_mode", "time_shift_alpha", "denoise_timesteps", "flow_batch_ratio",
        "t_sample_mode_for_flow", "t_sample_mode_for_consistency", "dt_sample_mode_for_consistency",
        "aux_loss_weight", "force_loss_weight", "foresight_loss_weight", "foresight_force_loss_weight",
    }
    architecture = {key: value for key, value in agent.items() if key not in excluded}
    architecture.setdefault("center_rotvec", False)
    if agent.get("foresight_force_loss_weight") is not None:
        # A non-null weight adds a head, regardless of its numerical value.
        architecture["foresight_force_loss_weight"] = True
    if agent.get("rgb_backbone_config"):
        rgb = dict(agent["rgb_backbone_config"])
        if rgb.get("tune_mode") in ("freeze", "full"):
            del rgb["tune_mode"]  # Only LoRA changes the encoder structure.
        if rgb.get("architecture") is not None:
            rgb["architecture"] = {
                key: value for key, value in rgb["architecture"].items()
                if key not in {"_name_or_path", "transformers_version"}
            }
        architecture["rgb_backbone_config"] = rgb
    return architecture


def _check_protocol(reference: dict, candidate: dict, checkpoint: Path, prefix: str = "") -> None:
    for key in reference | candidate:
        field = f"{prefix}{key}"
        if key not in reference or key not in candidate:
            missing = "reference" if key not in reference else "candidate"
            raise ValueError(f"{checkpoint}: incompatible {field} (absent from {missing})")
        expected, actual = reference[key], candidate[key]
        if isinstance(expected, dict) and isinstance(actual, dict):
            _check_protocol(expected, actual, checkpoint, f"{field}.")
        elif field == "env_runner.control_dt_s" and np.isclose(actual, expected, rtol=1e-6, atol=1e-9):
            continue
        elif actual != expected:
            raise ValueError(f"{checkpoint}: incompatible {field}: reference={expected!r}, candidate={actual!r}")


def run_pipeline(checkpoints, *, weights=None, inference_steps=None, action_steps=None,
                 selection_episodes=25, test_episodes=None, seed=None, device="cuda:0",
                 video=False, output_dir=None, skip_intermediate_observations: bool | None = None, randomize: bool | None = None):
    checkpoints = [Path(path).expanduser().resolve() for path in checkpoints]
    if len(checkpoints) < 2 or len(set(checkpoints)) != len(checkpoints):
        raise ValueError("Selection requires at least two distinct checkpoints. Use evaluate for a single checkpoint.")
    root = checkpoints[0].parent.parent

    def inspect_candidate(checkpoint: Path) -> tuple[dict, type]:
        loaded = load_checkpoint(checkpoint)
        cfg = loaded.effective_config
        try:
            resolved_weights, resolved_inference_steps, _ = select_inference_weights(
                loaded, weights=weights, inference_steps=inference_steps,
            )
            runner_class, resolved_action_steps, options = resolve_rollout_options(
                cfg, action_steps=action_steps,
                skip_intermediate_observations=skip_intermediate_observations, video=video, randomize=randomize,
            )
            dims = cfg["normalization_dims"]
            protocol = {
                "weights": resolved_weights, "inference_steps": resolved_inference_steps,
                "action_steps": resolved_action_steps, "action_key": cfg["action_key"],
                "agent": _policy_architecture(cfg["agent"]), "normalization_dims": dims,
                "normalization": {key: cfg["normalization"][key] for key in dims},
                "env_runner": {"_target_": cfg["env_runner"]["_target_"], **options},
            }
        except (KeyError, ValueError) as error:
            raise ValueError(f"{checkpoint}: {error}") from error
        return protocol, runner_class

    reference, runner_class = inspect_candidate(checkpoints[0])
    for checkpoint in checkpoints[1:]:
        candidate, _ = inspect_candidate(checkpoint)
        _check_protocol(reference, candidate, checkpoint)
    seed, test, selection = episode_seeds(
        runner_class, reference["env_runner"]["task_name"], seed, test_episodes,
        selection_episodes=selection_episodes,
    )
    directory = create_run_directory(root / "eval", output_dir)
    path = directory / "selection_result.json"
    record = {
        "selection_seeds": selection, "test_seeds": test, "seed": seed,
        "overrides": {"weights": weights, "inference_steps": inference_steps, "action_steps": action_steps, "randomize": randomize},
        "device": str(device), "test_video": video, "candidates": [],
        "skip_intermediate_observations": reference["env_runner"].get("skip_intermediate_observations", False),
    }
    rollout_options = dict(seed=seed, device=device, randomize=randomize,
                           skip_intermediate_observations=skip_intermediate_observations)
    for index, checkpoint in enumerate(checkpoints):
        result, result_path = evaluate_policy(
            checkpoint, weights=weights, inference_steps=inference_steps,
            action_steps=action_steps, seeds=selection, video=False,
            output_dir=directory / "candidates" / str(index), **rollout_options)
        record["candidates"].append({
            "checkpoint": os.path.relpath(checkpoint, directory),
            "result": os.path.relpath(result_path, directory),
            **{key: result[key] for key in ("statistics", "global_step", "weights", "inference_steps", "action_steps")},
        })
    winner = max(record["candidates"], key=candidate_score)
    record.update(ckpt_relpath=winner["checkpoint"], global_step=winner["global_step"])
    write_json(path, record)
    checkpoint = directory / winner["checkpoint"]
    _, result_path = evaluate_policy(
        checkpoint, weights=winner["weights"], inference_steps=winner["inference_steps"], action_steps=winner["action_steps"],
        seeds=test, video=video, output_dir=directory / "test", **rollout_options,
    )
    record["test_result"] = os.path.relpath(result_path, directory)
    write_json(path, record)
    return path
