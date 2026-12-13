import json
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from omegaconf import OmegaConf

from dexmani_policy.training.config import save_run_config


@contextmanager
def experiment_logger(cfg, *, resume_step=0):
    workspace = cfg.workspace
    directory = Path(workspace.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as resources:
        metrics = resources.enter_context((directory / "metrics.jsonl").open("a+b"))
        if resume_step:
            # Discard partial lines and updates newer than the last checkpoint.
            metrics.seek(0)
            while line := metrics.readline():
                if not line.endswith(b"\n") or json.loads(line)["step"] > resume_step:
                    metrics.truncate(metrics.tell() - len(line))
                    break
        save_run_config(cfg)
        run = None
        if workspace.get("wandb_enabled", True) and workspace.wandb_cfg is not None:
            os.environ.setdefault("WANDB_SILENT", "true")
            import wandb

            run = wandb.init(dir=str(directory), settings=wandb.Settings(disable_git=True), **workspace.wandb_cfg)
            resources.callback(run.finish)
            run.config.update(OmegaConf.to_container(cfg, resolve=True))

        def log(data, step):
            line = json.dumps({"step": step, **data}, ensure_ascii=False, allow_nan=False)
            metrics.write((line + "\n").encode())
            metrics.flush()
            if run is not None:
                run.log(data, step=step)

        yield log


def accumulate_metrics(totals, metrics, *, weight: int) -> None:
    """Accumulate detached scalars without synchronizing the device."""
    for key, value in metrics.items():
        totals[key] = totals.get(key, 0.0) + value.float() * weight


def to_log_scalars(metrics: dict[str, torch.Tensor]) -> dict[str, float]:
    """Transfer all scalar metrics to the host together."""
    return dict(zip(metrics, torch.stack(list(metrics.values())).tolist()))


def print_param_count(agent) -> None:
    total = trainable = 0
    for parameter in agent.parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
    print(f"[{type(agent).__name__}] parameters={total / 1e6:.2f} M, trainable={trainable / 1e6:.2f} M")
