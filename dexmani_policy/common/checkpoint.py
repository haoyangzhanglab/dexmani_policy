from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dexmani_policy.common.io_util import atomic_path


@dataclass
class Checkpoint:
    global_step: int
    model_state: dict[str, Any]
    optimizer_state: dict[str, Any]
    scheduler_state: dict[str, Any]
    effective_config: dict[str, Any]
    ema_model_state: dict[str, Any] | None = None
    rng_state: dict[str, Any] | None = None

    def require_rng_state(self, device_type: str) -> dict[str, Any]:
        if self.rng_state is None:
            raise ValueError("Training resume requires checkpoint rng_state")
        if device_type == "cuda" and self.rng_state["torch_cuda"] is None:
            raise ValueError("CUDA training resume requires a saved CUDA RNG state")
        return self.rng_state


def save_checkpoint(path: str | Path, checkpoint: Checkpoint, *, update_latest: bool = False) -> Path:
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as temporary:
        torch.save(vars(checkpoint), temporary)
    if update_latest:
        with atomic_path(path.with_name("latest.pt")) as temporary:
            temporary.unlink()
            temporary.symlink_to(path.name)
    return path


def load_checkpoint(path: str | Path) -> Checkpoint:
    import torch

    return Checkpoint(**torch.load(path, map_location="cpu", weights_only=True, mmap=True))


def policy_state_dict(model) -> dict:
    # Compiled backbones add _orig_mod to parameter names.
    return {name.replace("_orig_mod.", ""): value for name, value in model.state_dict().items()}
