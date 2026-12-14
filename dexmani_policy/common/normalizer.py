"""Affine transforms shared by policies, pretraining and inference."""

import torch
from torch import nn

from dexmani_policy.common.observations import FIXED_OBSERVATION_SHAPES


def fit_limits(chunks):
    extrema = (torch.aminmax(values, dim=0) for values in chunks)
    low, high = next(extrema)
    for chunk_min, chunk_max in extrema:
        low = torch.minimum(low, chunk_min)
        high = torch.maximum(high, chunk_max)
    low, high = low.float(), high.float()
    span = high - low
    constant = span < 1e-4
    scale = 2 / span.masked_fill(constant, 2)
    offset = -1 - scale * low
    offset[constant] = -low[constant]
    return scale, offset


def fit_mean_std(chunks):
    count = 0
    # A cached point cloud can hold tens of millions of rows. Bound the temporary FP64 copy.
    for values in (block for chunk in chunks for block in chunk.split(1 << 20)):
        n = len(values)
        variance, chunk_mean = torch.var_mean(values.double(), dim=0, correction=0)
        if count == 0:
            mean, m2 = chunk_mean, variance * n
        else:
            # Combine central moments, weighting each chunk by its sample count.
            delta = chunk_mean - mean
            m2 += variance * n + delta.square() * (count * n / (count + n))
            mean += delta * (n / (count + n))
        count += n
    std = (m2 / count).sqrt()
    scale = std.masked_fill(std < 1e-4, 1).reciprocal()
    return scale, -mean * scale


class FieldNormalizer(nn.Module):
    def __init__(self, scale, offset):
        super().__init__()
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.register_buffer("offset", torch.as_tensor(offset, dtype=torch.float32))

    def validate(self, key="field") -> None:
        if self.scale.shape != self.offset.shape:
            raise ValueError(f"Affine scale and offset for {key} must have identical shapes")
        valid = torch.isfinite(self.scale) & torch.isfinite(self.offset) & (self.scale != 0)
        if not valid.all():
            raise ValueError(f"Invalid affine parameters for {key}: expected finite values and nonzero scale")

    def normalize(self, value: torch.Tensor, *, channels: slice | None = None) -> torch.Tensor:
        scale, offset = self.scale, self.offset
        if channels is not None:
            scale, offset = scale[..., channels], offset[..., channels]
        return torch.addcmul(offset, value, scale)

    def unnormalize(self, value: torch.Tensor) -> torch.Tensor:
        return (value - self.offset).div_(self.scale)


class LinearNormalizer(nn.Module):
    def __init__(self, dims, modes, *, required_identity_fields=()):
        super().__init__()
        self.modes = dict(modes)
        self.fields = nn.ModuleDict()
        for key, width in dims.items():
            mode = self.modes[key]
            if mode == "identity":
                if key == "action":
                    raise ValueError("action must use limits or mean_std")
                continue
            if key == "rgb" or key in required_identity_fields:
                raise ValueError(f"{key} must use identity")
            if mode not in {"limits", "mean_std"}:
                raise ValueError(f"Invalid normalization mode for {key}: {mode!r}")
            shape = FIXED_OBSERVATION_SHAPES.get(key, (width,))
            self.fields[key] = FieldNormalizer(torch.ones(shape), torch.zeros(shape))

    def __getitem__(self, key) -> FieldNormalizer:
        return self.fields[key]

    def validate(self) -> None:
        for key, field in self.fields.items():
            field.validate(key)
