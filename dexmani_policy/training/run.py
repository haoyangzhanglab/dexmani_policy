"""Training outputs, metrics and deferred shutdown."""

from __future__ import annotations

import json
import signal
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any

from omegaconf import OmegaConf

from dexmani_policy.common.io import atomic_path, save_checkpoint
from dexmani_policy.common.runtime import get_rng_state

if TYPE_CHECKING:
    import torch

    from dexmani_policy.training.optimization import EMA


def save_training_state(
    path: Path,
    cfg: dict[str, Any],
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    ema: EMA | None,
) -> None:
    """Publish all state for resuming after a completed optimizer update."""
    save_checkpoint(
        path,
        {
            "global_step": step,
            "effective_config": cfg,
            "rng_state": get_rng_state(next(model.parameters()).device),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "ema_model_state": ema.model.state_dict() if ema is not None else None,
        },
    )


def init_run_output(cfg: dict[str, Any], *, resume: bool = False) -> Path:
    directory = Path(cfg["output_dir"])
    # Hydra may have created the parent. Claim the run before writing any artifacts.
    (directory / "checkpoints").mkdir(parents=True, exist_ok=resume)
    with atomic_path(directory / "config.yaml") as temporary:
        OmegaConf.save(cfg, temporary)
    return directory


@contextmanager
def training_run(
    cfg: dict[str, Any], *, resume_step: int = 0
) -> Iterator[tuple[Path, Callable[[int, dict[str, float]], None], Callable[[], int | None]]]:
    """Open the checkpoint destination, metric writer and deferred stop signal for this run."""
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

        def log(step: int, scalars: dict[str, float]) -> None:
            record: dict[str, float] = {"step": step}
            record.update((f"train/{key}", value) for key, value in scalars.items())
            line = json.dumps(record, ensure_ascii=False, allow_nan=False)
            metrics.write((line + "\n").encode())
            metrics.flush()

        # Let the trainer finish and save the current optimizer update before exiting.
        received: int | None = None

        def request_stop(signum: int, _: FrameType | None) -> None:
            nonlocal received
            if received is None:
                received = signum
                print(f"\n{signal.Signals(signum).name} — saving after this update.", flush=True)

        for sig in (signal.SIGINT, signal.SIGTERM):
            previous = signal.signal(sig, request_stop)
            resources.callback(signal.signal, sig, previous)
        yield directory / "checkpoints/latest.pt", log, lambda: received
