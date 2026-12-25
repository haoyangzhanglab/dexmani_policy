"""Torch precision, training RNG state and tensor dictionaries."""

import random
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch


@contextmanager
def torch_precision(**cudnn_flags: bool | int | None) -> Iterator[None]:
    """Limit convolution and matmul settings to one experiment in the current process."""
    previous = torch.get_float32_matmul_precision()
    with torch.backends.cudnn.flags(**cudnn_flags):
        try:
            torch.set_float32_matmul_precision("highest")
            yield
        finally:
            torch.set_float32_matmul_precision(previous)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_rng_state(device: torch.device) -> dict[str, Any]:
    """Capture process RNG, excluding DataLoader worker state."""
    # NumPy accepts lists for its state arrays; torch.load(weights_only=True) can read them.
    numpy_state = map_dict(
        np.random.get_state(legacy=False), lambda value: value.tolist() if isinstance(value, np.ndarray) else value
    )
    return {
        "python": random.getstate(),
        "numpy": numpy_state,
        "torch": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def set_rng_state(state: dict[str, Any], device: torch.device) -> None:
    if device.type == "cuda":
        if state["torch_cuda"] is None:
            raise ValueError("CUDA training resume requires a saved CUDA RNG state")
        torch.cuda.set_rng_state(state["torch_cuda"], device=device)

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def map_dict(x: dict[str, Any], func: Callable[[Any], Any]) -> dict[str, Any]:
    return {key: map_dict(value, func) if isinstance(value, dict) else func(value) for key, value in x.items()}
