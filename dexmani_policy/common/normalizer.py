"""Affine transforms shared by policies, pretraining and inference."""

from collections.abc import Iterable, Mapping, Sequence

import torch
from torch import nn

from dexmani_policy.common.rotation import rebase_eef_rotvec


def limits_affine(low: torch.Tensor, high: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    low, high = low.float(), high.float()
    span = high - low
    constant = span < 1e-4
    scale = 2 / span.masked_fill(constant, 2)
    offset = torch.where(constant, -low, -1 - scale * low)
    return scale, offset


def fit_limits(chunks: Iterable[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    extrema = (torch.aminmax(values, dim=0) for values in chunks)
    low, high = next(extrema)
    for chunk_min, chunk_max in extrema:
        low = torch.minimum(low, chunk_min)
        high = torch.maximum(high, chunk_max)
    return limits_affine(low, high)


def fit_mean_std(chunks: Iterable[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit population moments per channel without concatenating point-cloud frames."""
    # Bound the temporary FP64 copy even when all episodes are cached together.
    moments = (
        (len(block), torch.var_mean(block.double(), dim=0, correction=0))
        for chunk in chunks
        for block in chunk.split(1 << 20)
    )
    count, (variance, mean) = next(moments)
    m2 = variance * count
    for n, (variance, chunk_mean) in moments:
        # Merge sums of squared deviations, including the distance between block means.
        delta = chunk_mean - mean
        m2 += variance * n + delta.square() * (count * n / (count + n))
        mean += delta * (n / (count + n))
        count += n
    std = (m2 / count).sqrt()
    scale = std.masked_fill(std < 1e-4, 1).reciprocal()
    return scale, -mean * scale


FITTERS = {"limits": fit_limits, "mean_std": fit_mean_std}


class FieldNormalizer(nn.Module):
    """Apply the same affine transform at every time step and point of a field."""

    def __init__(self, scale: torch.Tensor, offset: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.register_buffer("offset", torch.as_tensor(offset, dtype=torch.float32))

    def validate(self, key: str) -> None:
        if self.scale.shape != self.offset.shape:
            raise ValueError(f"Affine scale and offset for {key} must have identical shapes")
        valid = torch.isfinite(self.scale) & torch.isfinite(self.offset) & (self.scale != 0)
        if not valid.all():
            raise ValueError(f"Invalid affine parameters for {key}: expected finite values and nonzero scale")

    def check_width(self, value: torch.Tensor) -> None:
        # A single state or output channel must never broadcast to all joints.
        if value.shape[-1:] != self.scale.shape:
            raise ValueError(f"Expected {self.scale.numel()} channels, got {tuple(value.shape)}")

    def normalize(self, value: torch.Tensor) -> torch.Tensor:
        self.check_width(value)
        return torch.addcmul(self.offset, value, self.scale)

    def unnormalize(self, value: torch.Tensor) -> torch.Tensor:
        self.check_width(value)
        return (value - self.offset).div_(self.scale)


def normalize_actions(actions: torch.Tensor, field: FieldNormalizer, *, center_rotvec: bool) -> torch.Tensor:
    """Use the same physical coordinates in action pretraining and policy learning."""
    return field.normalize(rebase_eef_rotvec(actions) if center_rotvec else actions)


class LinearNormalizer(nn.ModuleDict):
    """Register per-channel transforms as checkpoint buffers, omitting identity fields."""

    def __init__(self, shape_meta: Mapping[str, Sequence[int]], modes: Mapping[str, str]) -> None:
        super().__init__()
        self.fitters = {}
        for key, shape in shape_meta.items():
            mode = modes[key]
            if mode == "identity":
                if key == "action":
                    raise ValueError("action must use limits or mean_std")
                continue
            if key == "rgb":
                raise ValueError("rgb must use identity")
            self.fitters[key] = FITTERS[mode]
            # State, actions and clouds all share one affine transform per channel.
            width = shape[-1]
            self[key] = FieldNormalizer(torch.ones(width), torch.zeros(width))

    def normalize(self, observations: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Apply the learned affine transforms and pass identity fields through."""
        return {key: self[key].normalize(value) if key in self else value for key, value in observations.items()}

    def validate(self) -> None:
        for key, field in self.items():
            field.validate(key)
