"""Flow-matching time distributions and Euler integration grids."""

import torch
from torch.distributions import Beta

from dexmani_policy.common.config import positive_float, positive_int


def shift_time_to_noise(t: torch.Tensor, alpha: float) -> torch.Tensor:
    """Shift training times using the transform in https://arxiv.org/abs/2606.05737."""

    if alpha == 1.0:
        return t
    # Avoid cancellation near alpha=0 and overflow for alpha beyond the FP32 range.
    u = t.double()
    return (u / (u + alpha * (1.0 - u))).to(t.dtype)


def euler_time_grid(num_steps: int, reference: torch.Tensor) -> torch.Tensor:
    step_size = 1.0 / num_steps
    return torch.tensor(
        [step * step_size for step in range(num_steps)],
        device=reference.device,
        dtype=torch.float32,
    )


class TimeSampler:
    def __init__(self, num_steps: int | None = None) -> None:
        self.num_steps = None if num_steps is None else positive_int(num_steps, "num_steps")

    def sample(
        self,
        batch_size: int,
        mode: str,
        device: str | torch.device,
        *,
        time_shift_alpha: float = 3.0,
    ) -> torch.Tensor:
        if mode in {"uniform", "shifted_uniform"}:
            alpha = (
                positive_float(time_shift_alpha, "time_shift_alpha")
                if mode == "shifted_uniform" else None
            )
            t = torch.rand(batch_size, device=device, dtype=torch.float32)
            return t if alpha is None else shift_time_to_noise(t, alpha)
        if mode == "beta":
            distribution = Beta(
                torch.ones((), device=device, dtype=torch.float32),
                torch.full((), 1.5, device=device, dtype=torch.float32),
                validate_args=False,
            )
            return 0.999 * distribution.sample(torch.Size((batch_size,)))
        if mode == "discrete":
            if self.num_steps is None:
                raise ValueError("Discrete time sampling requires num_steps")
            return (
                torch.randint(0, self.num_steps, (batch_size,), device=device).float()
                / self.num_steps
            )
        raise ValueError(f"Unknown time sampling mode: {mode}")
