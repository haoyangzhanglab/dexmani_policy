"""Training time distributions for rectified and consistency flow."""

import torch

from dexmani_policy.common.config import positive_float, positive_int


def shift_time_to_noise(t: torch.Tensor, alpha: float) -> torch.Tensor:
    """Shift training times using the transform in https://arxiv.org/abs/2606.05737."""

    alpha = positive_float(alpha, "time_shift_alpha")
    if alpha == 1.0:
        return t
    return t / (t + alpha * (1.0 - t))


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
        if mode in {"beta", "uniform", "shifted_uniform"}:
            t = torch.rand(batch_size, device=device, dtype=torch.float32)
            if mode == "beta":
                # Inverse CDF of Beta(1, 1.5).
                return 0.999 * (1.0 - (1.0 - t).pow(2.0 / 3.0))
            if mode == "shifted_uniform":
                return shift_time_to_noise(t, time_shift_alpha)
            return t
        if mode == "discrete":
            if self.num_steps is None:
                raise ValueError("Discrete time sampling requires num_steps")
            return (
                torch.randint(0, self.num_steps, (batch_size,), device=device).float()
                / self.num_steps
            )
        raise ValueError(f"Unknown time sampling mode: {mode}")
