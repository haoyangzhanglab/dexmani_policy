"""Training outputs, metrics and deferred shutdown."""

import json
import signal
from contextlib import ExitStack, contextmanager
from pathlib import Path

from omegaconf import OmegaConf

from dexmani_policy.common.io import atomic_path


def init_run_output(cfg: dict, *, resume=False) -> Path:
    directory = Path(cfg["output_dir"])
    # Hydra may have created the parent. Claim the run before writing any artifacts.
    (directory / "checkpoints").mkdir(parents=True, exist_ok=resume)
    with atomic_path(directory / "config.yaml") as temporary:
        OmegaConf.save(cfg, temporary)
    return directory


@contextmanager
def training_run(cfg: dict, *, resume_step=0):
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

        def log(step, scalars):
            record = {"step": step}
            record.update((f"train/{key}", value) for key, value in scalars.items())
            line = json.dumps(record, ensure_ascii=False, allow_nan=False)
            metrics.write((line + "\n").encode())
            metrics.flush()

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
        yield directory / "checkpoints/latest.pt", log, lambda: received
