"""Evaluate a policy checkpoint on DexManiSim or DexJoCo."""

import argparse

from dexmani_policy.evaluation.rollout import evaluate_policy
from dexmani_policy.evaluation.seeds import EVAL_GROUP_SIZE


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("run_dir", help="Training run directory")
    parser.add_argument("--checkpoint", help="Absolute path or path relative to run_dir (default: checkpoints/latest.pt)")
    parser.add_argument("--weights", choices=("ema", "raw"), help="Inference weights (default from checkpoint)")
    parser.add_argument("--eval-seeds", nargs="+", type=int,
                        help="DexManiSim group IDs or DexJoCo environment seeds, in run order (default: 0 1 2)")
    parser.add_argument("--episodes-per-seed", type=int,
                        help=f"Episodes per group (default: {EVAL_GROUP_SIZE}). "
                             f"DexManiSim uses the first N of {EVAL_GROUP_SIZE}.")
    parser.add_argument("--device", help="Inference device (default: cuda:0)")
    parser.add_argument("--inference-steps", type=int)
    parser.add_argument("--action-steps", type=int)
    parser.add_argument("--output-dir", help="Empty result directory (default: run_dir/eval/<eval_id>)")
    parser.add_argument("--video", action="store_true", help="Save episode videos")
    parser.add_argument("--save-replay", action="store_true", help="Save controls and reset state for replay")
    parser.add_argument("--randomize", action=argparse.BooleanOptionalAction,
                        help="DexJoCo visual randomization (enabled: rand_full, default: rand_obj). "
                             "Dynamics randomization is always off.")
    parser.add_argument("--skip-intermediate-observations", action=argparse.BooleanOptionalAction,
                        help="Only read frames used for inference (DexManiSim, without video)")
    parser.add_argument("--env-rebuild-interval", type=int,
                        help="Build a fresh DexManiSim environment every N episodes (0 reuses it within the group)")
    evaluate_policy(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
