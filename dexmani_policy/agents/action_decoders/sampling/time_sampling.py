"""Training time distributions for rectified and consistency flow."""

import torch


def sample_time(
    actions: torch.Tensor, mode: str, *,
    num_steps: int | None = None, time_shift_alpha: float | None = None,
) -> torch.Tensor:
    batch_size, device = actions.shape[0], actions.device
    if mode == "discrete" and num_steps is not None:
        return torch.randint(0, num_steps, (batch_size,), device=device).float() / num_steps
    t = torch.rand(batch_size, device=device, dtype=torch.float32)
    if mode == "uniform":
        return t
    if mode == "beta":
        # Inverse CDF of Beta(1, 1.5).
        return 0.999 * (1.0 - (1.0 - t).pow(2.0 / 3.0))
    if mode == "shifted_uniform" and time_shift_alpha is not None:
        return t if time_shift_alpha == 1.0 else t / (t + time_shift_alpha * (1.0 - t))
    raise ValueError(f"Unsupported time sampling mode: {mode}")
