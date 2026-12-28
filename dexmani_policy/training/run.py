"""Training outputs, metrics and deferred shutdown."""

from __future__ import annotations

import json
import signal
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any, TextIO

from omegaconf import OmegaConf

from dexmani_policy.common.io import atomic_path, save_checkpoint
from dexmani_policy.common.runtime import get_rng_state

if TYPE_CHECKING:
    import torch
    from torch import nn

    from dexmani_policy.training.ema import EMA


@contextmanager
def open_log(cfg: dict[str, Any], *, resume_step: int = 0) -> Iterator[TextIO]:
    """Claim a new run or discard log entries past the last completed checkpoint."""
    run_dir = Path(cfg["output_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)

    with (run_dir / "metrics.jsonl").open("a+" if resume_step else "x", buffering=1) as log:
        if resume_step:
            log.seek(0)
            valid_end = 0

            while line := log.readline():
                if not line.endswith("\n") or json.loads(line)["step"] > resume_step:
                    log.truncate(valid_end)
                    break
                valid_end = log.tell()

        with atomic_path(run_dir / "config.yaml") as temporary:
            OmegaConf.save(cfg, temporary)
        yield log


@dataclass
class TrainingRun:
    """Save metrics and checkpoints at completed optimizer updates."""

    cfg: dict[str, Any]
    metrics: TextIO
    signum: int | None = None

    def request_stop(self, signum: int, _: FrameType | None) -> None:
        if self.signum is None:
            self.signum = signum
            print(f"\n{signal.Signals(signum).name} — saving after this update.", flush=True)

    def log(self, step: int, scalars: dict[str, float]) -> None:
        record = {"step": step, **{f"train/{key}": value for key, value in scalars.items()}}
        print(json.dumps(record, allow_nan=False), file=self.metrics)

    def save(self, step: int, model: nn.Module, optimizer: torch.optim.Optimizer, ema: EMA | None) -> None:
        path = Path(self.cfg["output_dir"]) / "checkpoints/latest.pt"
        save_checkpoint(
            path,
            {
                "global_step": step,
                "effective_config": self.cfg,
                "rng_state": get_rng_state(next(model.parameters()).device),
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "ema_model_state": ema.model.state_dict() if ema is not None else None,
            },
        )
        print(f"Saved {path} at step {step}")


@contextmanager
def open_run(cfg: dict[str, Any], *, resume_step: int) -> Iterator[TrainingRun]:
    """Defer interruption until the current optimizer update has been saved."""
    with open_log(cfg, resume_step=resume_step) as log, ExitStack() as handlers:
        run = TrainingRun(cfg, log)
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous = signal.signal(sig, run.request_stop)
            handlers.callback(signal.signal, sig, previous)
        yield run
