"""Evaluate one explicit policy checkpoint."""

import argparse

from dexmani_policy.evaluation.rollout import evaluate_policy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--weights", choices=("raw", "ema"))
    parser.add_argument("--inference-steps", type=int)
    parser.add_argument("--action-steps", type=int)
    parser.add_argument("--env-rebuild-interval", type=int, help="Build a fresh simulator every N episodes (0 reuses it)")
    episodes = parser.add_mutually_exclusive_group()
    episodes.add_argument("--episodes", type=int, help="Episode count (default 50 for DexJoCo, 100 for other environments)")
    parser.add_argument("--seed", type=int, help="DexJoCo start seed (default 1000) or simulation sampling seed (default 1024)")
    episodes.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--video", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--randomize", action=argparse.BooleanOptionalAction, help="DexJoCo visual randomization (rand_full / rand_obj)")
    parser.add_argument("--skip-intermediate-observations", action=argparse.BooleanOptionalAction,
                        help="Only read frames used for inference (built-in simulation, without video)")
    parser.add_argument("--output-dir")
    args = parser.parse_args(argv)
    evaluate_policy(**vars(args))


if __name__ == "__main__":
    main()
