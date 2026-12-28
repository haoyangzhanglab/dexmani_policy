"""Summarize independent training seeds from RUN/eval/NAME/result_details.json as CSV."""

import argparse
import csv
import json
import re
import sys
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from dexmani_policy.evaluation import INFERENCE_FIELDS

MetricsBySeed = dict[int, dict[str, Any]]  # One set of evaluation statistics per training seed.
RunGroups = dict[tuple[str, ...], tuple[dict[str, Any], MetricsBySeed]]
EpisodePlan = list[tuple[int, list[int]]]  # Each evaluation seed has an ordered list of episode seeds.

# Policies can use different cameras, point clouds and control interfaces on the same trials.
POLICY_ENV_KEYS = {
    "control_mode",
    "render_mode",
    "camera_height",
    "camera_width",
    "rgb_key",
    "render_height",
    "render_width",
    "offsamples",
    "num_points",
    "workspace",
}


def variant_value(config: dict[str, Any], path: Sequence[str]) -> str:
    # An encoder trained from scratch has no upstream stage. Keep all other lookups strict.
    if path[0] == "pretraining" and "pretraining" not in config:
        init = config["initialization"]
        if "encoder" in init and init["encoder"] is None:
            return "scratch"

    value: Any = config
    for part in path:
        value = value[int(part) if isinstance(value, list) else part]
    return str(value)


def remove_run_settings(cfg: dict[str, Any]) -> None:
    """Reduce the parsed record in place after --by has read the original values."""
    # The rollout protocol records the actual environment.
    del cfg["output_dir"], cfg["zarr_path"], cfg["env_runner"]
    del cfg["dataset"]["stream_fields"]
    cfg["dataloader"] = {"batch_size": cfg["dataloader"]["batch_size"]}

    stages = [cfg["training"]]
    if "pretraining" in cfg:
        # Only ignore an artifact path when its training conditions are known.
        stages.append(cfg["pretraining"]["training"])
        for key in ("codebook", "action_vae", "encoder"):
            cfg["initialization"].pop(key, None)

    for training in stages:
        del training["seed"], training["device"]
        # Epoch-based VQ-VAE pretraining has no step intervals.
        training.pop("log_interval_steps", None)
        training.pop("save_interval_steps", None)

    if "decoder" not in cfg["policy"]:
        return

    decoder = cfg["policy"]["decoder"]
    # Compare actual sampling settings once. Keep n_action_steps because it also sets training windows.
    for key, field in INFERENCE_FIELDS.items():
        if field in cfg["protocol"]:
            del decoder[key]
    if decoder.get("time_sample_mode") != "shifted_uniform":
        decoder.pop("time_shift_alpha", None)


def group_runs(paths: Iterable[Path], variant_paths: Sequence[Sequence[str]]) -> RunGroups:
    """Pair trials across policies and check experiment settings across training seeds."""
    groups: RunGroups = {}
    plans: dict[tuple[str, str], tuple[dict[str, Any], EpisodePlan]] = {}

    for path in paths:
        result = json.loads(path.read_text())
        if "statistics" not in result:
            raise ValueError(f"Incomplete evaluation: {path}")

        cfg = result["config"]
        cfg.update(protocol=result["protocol"], global_step=result["global_step"], weights=result["weights"])
        task = (result["protocol"]["simulator"], cfg["task_name"])
        variants = (variant_value(cfg, parts) for parts in variant_paths)
        group = (*task, cfg["policy_name"], *variants)
        train_seed = cfg["training"]["seed"]

        remove_run_settings(cfg)
        reference_cfg, runs = groups.setdefault(group, (cfg, {}))
        if train_seed in runs:
            raise ValueError(
                f"{group} repeats training seed {train_seed}. Select one --eval or split variants with --by."
            )

        # Identical seeds only pair trials under the same scene and dynamics settings.
        env_kwargs = cfg["protocol"]["env_kwargs"]
        scene = {key: value for key, value in env_kwargs.items() if key not in POLICY_ENV_KEYS}
        episode_plan = [
            (seed_result["eval_seed"], [trial["episode_seed"] for trial in seed_result["episodes"]])
            for seed_result in result["seed_results"]
        ]
        ref_scene, ref_plan = plans.setdefault(task, (scene, episode_plan))
        if scene != ref_scene:
            raise ValueError(f"Different environment settings for {task}: {ref_scene} vs {scene} in {path}")
        if episode_plan != ref_plan:
            raise ValueError(f"Different episode plans for {task}. Check {path} or select one --eval.")

        if reference_cfg != cfg:
            raise ValueError(f"Inconsistent settings in {group}. Check {path} or split variants with --by.")
        runs[train_seed] = result["statistics"]

    return groups


def summarize(root: Path, *, by: Sequence[str], evaluation: str) -> Iterator[tuple[str | float | int, ...]]:
    # Resolve list indices such as policy.backbone.down_dims[0] once for the table.
    variant_paths = [re.sub(r"\[(-?\d+)\]", r".\1", key).split(".") for key in by]
    paths = sorted(root.rglob(f"eval/{evaluation}/result_details.json"))
    groups = group_runs(paths, variant_paths)
    if not groups:
        raise FileNotFoundError(f"No eval/{evaluation}/result_details.json under {root}")

    for group, (cfg, runs) in sorted(groups.items()):
        # Each trained model contributes one rate, already averaged over its evaluation seeds.
        success_pct = [100 * stats["success_rate_mean"] for stats in runs.values()]
        steps_by_seed = [stats["avg_steps"] for stats in runs.values() if stats["avg_steps"] is not None]
        train_seeds = " ".join(map(str, sorted(runs)))
        train_std_pp = round(stdev(success_pct), 2) if len(success_pct) > 1 else ""

        num_demos = len({episode[0] for episode in cfg["training_windows"]["episodes"]})
        num_episodes = next(iter(runs.values()))["n_episodes"]

        yield (
            *group,
            train_seeds,
            num_demos,
            num_episodes,
            round(mean(success_pct), 2),
            train_std_pp,
            round(mean(steps_by_seed), 2) if steps_by_seed else "",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--by",
        nargs="+",
        default=[],
        help="Group by experiment settings, e.g. pretraining.model.delta_weight protocol.action_steps",
    )
    parser.add_argument("--eval", default="*", help="Name of one evaluation directory per run")
    args = parser.parse_args()

    rows = list(summarize(args.root, by=args.by, evaluation=args.eval))
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "simulator",
            "task",
            "policy",
            *args.by,
            "train_seeds",
            "train_demos",
            "eval_episodes",
            "success_pct",
            "train_std_pp",
            "avg_steps",
        ]
    )
    writer.writerows(rows)


if __name__ == "__main__":
    main()
