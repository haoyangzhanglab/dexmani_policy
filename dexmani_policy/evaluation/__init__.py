"""Shared evaluation and replay defaults for the Python and command-line entry points."""

DEFAULT_EVAL_SEEDS = (0, 1, 2)
DEFAULT_EPISODES_PER_SEED = 50
CAMERA_MODALITIES = ("rgb", "depth", "point_cloud")
EXPORT_MODALITIES = (*CAMERA_MODALITIES, "model_point_cloud")
