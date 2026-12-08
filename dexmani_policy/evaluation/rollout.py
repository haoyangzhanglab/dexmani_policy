import os
import tempfile
from pathlib import Path
from time import strftime

import torch
from hydra.utils import get_class

from dexmani_policy.common.checkpoint import load_checkpoint
from dexmani_policy.common.image_util import rgb_preprocessing_kwargs
from dexmani_policy.common.io_util import cleanup_on_exit, write_json
from dexmani_policy.common.pytorch_util import set_seed
from dexmani_policy.deployment import restore_policy, select_inference_weights
from dexmani_policy.env_runner.dexjoco_runner import DexJoCoRunner
from dexmani_policy.env_runner.sim_runner import SimRunner, resolve_action_steps
from dexmani_policy.evaluation.metrics import summarize_episodes
from dexmani_policy.evaluation.seeds import episode_seeds


def resolve_rollout_options(
    cfg: dict, *, action_steps: int | None, skip_intermediate_observations: bool | None, video: bool,
    randomize: bool | None = None, env_rebuild_interval: int | None = None,
) -> tuple[type, int, dict]:
    options = dict(cfg["env_runner"])
    target = options.pop("_target_")
    try:
        runner_class = get_class(target)
    except ImportError as error:
        raise ValueError(f"Cannot load env_runner._target_={target!r}: {error}") from error
    env_kwargs = dict(options.get("env_kwargs") or {})
    action_key = cfg["action_key"]
    if runner_class is SimRunner:
        if action_key == "action_rotvec":
            raise ValueError("The built-in SimRunner does not support action_key='action_rotvec'")
        env_kwargs = SimRunner.resolve_env_kwargs(env_kwargs)
    if issubclass(runner_class, DexJoCoRunner):
        if action_key != "action_rotvec":
            raise ValueError(f"{runner_class.__name__} requires action_key='action_rotvec', got {action_key!r}")
        env_kwargs.setdefault("randomize", cfg["training_data"]["train_group"] == "rand_full")
        if randomize is not None:
            env_kwargs["randomize"] = randomize
        options["data_processing"] = cfg["data_processing"]
    elif randomize is not None:
        raise ValueError("--randomize/--no-randomize requires a DexJoCo runner")
    if env_rebuild_interval is not None:
        if not issubclass(runner_class, SimRunner):
            raise ValueError("--env-rebuild-interval requires a SimRunner")
        options["env_rebuild_interval"] = env_rebuild_interval
    if runner_class in (SimRunner, DexJoCoRunner):
        options["env_rebuild_interval"] = runner_class.resolve_rebuild_interval(options.get("env_rebuild_interval"))
        configured_skip = options.setdefault("skip_intermediate_observations", False)
        if skip_intermediate_observations is None:
            skip_intermediate_observations = configured_skip
    if skip_intermediate_observations and (runner_class is not SimRunner or video):
        raise ValueError("--skip-intermediate-observations requires the built-in SimRunner and video=False")
    if skip_intermediate_observations is not None and "skip_intermediate_observations" in options:
        options["skip_intermediate_observations"] = skip_intermediate_observations
    agent = cfg["agent"]
    steps = resolve_action_steps(
        action_steps, n_action_steps=agent["n_action_steps"], future_steps=agent["horizon"] - agent["n_obs_steps"] + 1,
    )
    fields = [key for key in cfg["normalization_dims"] if key != "action"]
    options.update(
        env_kwargs=env_kwargs, control_dt_s=cfg["control_dt_s"], n_obs_steps=agent["n_obs_steps"],
        sensor_modalities=fields,
        rgb_preprocessing=rgb_preprocessing_kwargs(cfg["dataset"]) if "rgb" in fields else {},
    )
    return runner_class, steps, options


def create_run_directory(root, directory=None):
    if directory is None:
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=strftime("%Y%m%d_%H%M%S_"), dir=root))
    directory = Path(directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {directory}")
    return directory


def evaluate_policy(checkpoint, *, weights=None, inference_steps=None, action_steps=None,
                    seeds=None, episodes=None, seed=None, device="cuda:0", video=False,
                    output_dir=None, skip_intermediate_observations: bool | None = None, env_rebuild_interval=None,
                    randomize: bool | None = None):
    """Run one checkpoint with explicit or deterministically sampled evaluation seeds."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    loaded = load_checkpoint(checkpoint)
    cfg = loaded.effective_config
    weights, inference_steps, state_dict = select_inference_weights(
        loaded, weights=weights, inference_steps=inference_steps,
    )
    global_step = loaded.global_step
    del loaded
    runner_class, action_steps, options = resolve_rollout_options(
        cfg, action_steps=action_steps, skip_intermediate_observations=skip_intermediate_observations,
        video=video, randomize=randomize, env_rebuild_interval=env_rebuild_interval,
    )
    seed, seeds, _ = episode_seeds(runner_class, options["task_name"], seed, episodes, seeds=seeds)
    directory = create_run_directory(checkpoint.parent.parent / "eval", output_dir)
    path = directory / "result_details.json"
    render_mode = options["env_kwargs"].get("render_mode")
    if render_mode == "human" and not os.environ.get("DISPLAY"):
        raise RuntimeError("Viewer requires an X11/XWayland DISPLAY")
    set_seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("highest")
    agent = restore_policy(cfg, state_dict, device)
    del state_dict
    runner = runner_class(**options)
    record = dict(checkpoint=os.path.relpath(checkpoint, path.parent), global_step=global_step, weights=weights,
                  control_dt_s=cfg["control_dt_s"],
                  inference_steps=inference_steps, action_steps=action_steps, seeds=seeds,
                  seed=seed, device=str(device), video=video,
                  skip_intermediate_observations=options.get("skip_intermediate_observations", False),
                  episodes=[], statistics=None, completed=False, **agent.inference_metadata)
    record["protocol"] = {
        "runner": cfg["env_runner"]["_target_"], "action_key": cfg["action_key"],
        **{key: options[key] for key in ("task_name", "sensor_modalities", "env_kwargs", "rgb_preprocessing")},
    }
    if isinstance(runner, SimRunner):
        record["env_rebuild_interval"] = runner.env_rebuild_interval
    write_json(path, record)
    video_directory = directory / "videos" / runner.task_name if video else None
    results = runner.run(agent, seeds=seeds, inference_steps=inference_steps,
                         action_steps=action_steps, video_save_dir=video_directory)
    with cleanup_on_exit(results.close):
        for episode in results:
            if isinstance(runner, DexJoCoRunner) and not record["episodes"]:
                record["dexjoco"] = {**runner.benchmark, "train_group": cfg["training_data"]["train_group"]}
            video_path = episode.get("video")
            if video_path is not None:
                episode["video"] = os.path.relpath(video_path, directory)
            record["episodes"].append(episode)
            record["statistics"] = summarize_episodes(record["episodes"])
            write_json(path, record)
    record["completed"] = True
    write_json(path, record)
    print(f"{record['statistics']}; {path}")
    return record, path
