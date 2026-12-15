"""Summarize independent training seeds from RUN/eval/NAME/result_details.json as CSV."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from omegaconf import OmegaConf


def summarize(root, *, by, evaluation):
    groups = defaultdict(dict)
    group_settings = {}
    for path in sorted(root.rglob(f"eval/{evaluation}/result_details.json")):
        result = json.loads(path.read_text())
        if "statistics" not in result:
            raise ValueError(f"Incomplete evaluation: {path}")

        # Keep training defaults and the actual rollout settings separately addressable.
        cfg = OmegaConf.load(path.parents[2] / "config.yaml")
        cfg.protocol = result["protocol"]
        variant = tuple(str(OmegaConf.select(cfg, key)) for key in by)
        group = (cfg.task_name, cfg.policy_name, *variant)
        seed = cfg.training.seed
        runs = groups[group]
        if seed in runs:
            raise ValueError(f"{group} repeats training seed {seed}. Select one --eval or split variants with --by.")

        # Device and reporting frequency may change between runs of the same experiment.
        runtime = {"seed", "device", "log_interval_steps", "save_interval_steps"}
        training = {key: value for key, value in cfg.training.items() if key not in runtime}
        episodes = [(s["eval_seed"], [e["episode_seed"] for e in s["episodes"]]) for s in result["seed_results"]]
        settings = (
            cfg.policy, cfg.shape_meta, cfg.normalization, cfg.dataset, cfg.data_processing, cfg.training_windows,
            cfg.horizon, cfg.n_obs_steps, cfg.n_action_steps,
            cfg.optimizer, training, cfg.ema if training["use_ema"] else None,
            cfg.dataloader.batch_size, cfg.dataloader.shuffle, cfg.dataloader.drop_last,
            result["global_step"], result["weights"], cfg.protocol, episodes,
        )
        if group_settings.setdefault(group, settings) != settings:
            raise ValueError(f"Settings differ in {group}. Check {path} or split variants with --by.")
        runs[seed] = result["statistics"]

    if not groups:
        raise FileNotFoundError(f"No eval/{evaluation}/result_details.json under {root}")
    for group, runs in sorted(groups.items()):
        # Each model contributes one success rate, already averaged over its evaluation seeds.
        rates = [100 * stats["success_rate_mean"] for stats in runs.values()]
        steps = [stats["avg_steps"] for stats in runs.values() if stats["avg_steps"] is not None]
        seeds = " ".join(map(str, sorted(runs)))
        std = round(stdev(rates), 2) if len(rates) > 1 else ""
        yield (*group, seeds, round(mean(rates), 2), std, round(mean(steps), 2) if steps else "")


def main():
    parser = argparse.ArgumentParser(prog="summarize.sh", description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--by", nargs="+", default=[],
        help="Group by training or evaluation keys, e.g. policy.encoder.use_tactile protocol.action_steps",
    )
    parser.add_argument("--eval", default="*", help="Name of one evaluation directory per run")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(["task", "policy", *args.by, "train_seeds", "success_pct", "train_std_pp", "avg_steps"])
    writer.writerows(summarize(args.root, by=args.by, evaluation=args.eval))


if __name__ == "__main__":
    main()
