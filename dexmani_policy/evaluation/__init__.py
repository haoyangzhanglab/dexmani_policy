"""Shared evaluation and replay defaults for the Python and command-line entry points."""

from collections.abc import Sequence

DEFAULT_EVAL_SEEDS = (0, 1, 2)
DEFAULT_EPISODES_PER_SEED = 50
CAMERA_MODALITIES = ("rgb", "depth", "point_cloud")
EXPORT_MODALITIES = (*CAMERA_MODALITIES, "model_point_cloud")

# Decoder defaults whose effective values come from PolicyInfo at rollout time.
INFERENCE_FIELDS = {
    "num_inference_steps": "inference_steps",
    "sampler": "sampler",
    "timestep_spacing": "timestep_spacing",
    "inference_init": "inference_init",
}


def validate_seeds(seeds: Sequence[int], name: str) -> None:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"{name} must contain at least one seed and no duplicates")
