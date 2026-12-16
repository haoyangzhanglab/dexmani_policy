"""Training outputs, metrics and deferred shutdown."""

import json
import os
import signal
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from omegaconf import OmegaConf

from dexmani_policy.common.io import atomic_path


def init_run_output(cfg: dict, *, resume=False) -> Path:
    directory = Path(cfg["workspace"]["output_dir"])
    # Hydra may have created the parent. Claim the run before writing any artifacts.
    (directory / "checkpoints").mkdir(parents=True, exist_ok=resume)
    with atomic_path(directory / "config.yaml") as temporary:
        OmegaConf.save(cfg, temporary)
    return directory


@contextmanager
def training_run(cfg: dict, *, resume_step=0):
    workspace = cfg["workspace"]
    wandb_cfg = workspace["wandb_cfg"] if workspace.pop("wandb_enabled", True) else None
    directory = init_run_output(cfg, resume=bool(resume_step))
    with ExitStack() as resources:
        metrics = resources.enter_context((directory / "metrics.jsonl").open("a+b"))
        if resume_step:
            # Discard partial lines and updates newer than the last checkpoint.
            metrics.seek(0)
            while line := metrics.readline():
                if not line.endswith(b"\n") or json.loads(line)["step"] > resume_step:
                    metrics.truncate(metrics.tell() - len(line))
                    break
        run = None
        if wandb_cfg is not None:
            os.environ.setdefault("WANDB_SILENT", "true")
            import wandb

            run = wandb.init(
                config=cfg, dir=str(directory), settings=wandb.Settings(disable_git=True), **wandb_cfg,
            )
            resources.callback(run.finish)

        def log(data, step):
            line = json.dumps({"step": step, **data}, ensure_ascii=False, allow_nan=False)
            metrics.write((line + "\n").encode())
            metrics.flush()
            if run is not None:
                run.log(data, step=step)

        # Let the trainer finish and save the current optimizer update before exiting.
        received = None

        def request_stop(signum, _):
            nonlocal received
            if received is None:
                received = signum
                print(f"\n{signal.Signals(signum).name} — saving after this update.", flush=True)

        for sig in (signal.SIGINT, signal.SIGTERM):
            previous = signal.signal(sig, request_stop)
            resources.callback(signal.signal, sig, previous)
        yield log, lambda: received is not None

    if received is not None:
        raise SystemExit(128 + received)


def accumulate_metrics(totals, loss, metrics, *, weight: int) -> None:
    """Accumulate detached scalars without synchronizing the device."""
    for key, value in {**metrics, "loss": loss}.items():
        term = value.detach().float()
        if weight != 1:
            term = term * weight
        totals[key] = totals[key] + term if key in totals else term


def mean_metrics(totals, weight):
    """Average and transfer all metrics together, only on logging steps."""
    values = torch.stack(list(totals.values()))
    if weight != 1:
        values.div_(weight)
    return dict(zip(totals, values.tolist()))
