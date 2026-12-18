"""Affine transforms shared by policies, pretraining and inference."""

import torch
from torch import nn

from dexmani_policy.common.observations import CALIBRATED_POINT_CLOUD_FIELDS, POINT_CLOUD_FIELDS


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
    offset = torch.where(constant, -low, -1 - scale * low)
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

    def affine_params(self, value: torch.Tensor, channels: slice | None = None):
        scale, offset = self.scale, self.offset
        if channels is not None:
            scale, offset = scale[..., channels], offset[..., channels]
        # A single state or output channel must never broadcast to all joints.
        if scale.ndim and value.shape[-scale.ndim:] != scale.shape:
            raise ValueError(f"Expected trailing dimensions {tuple(scale.shape)}, got {tuple(value.shape)}")
        return scale, offset

    def normalize(self, value: torch.Tensor, *, channels: slice | None = None) -> torch.Tensor:
        scale, offset = self.affine_params(value, channels)
        return torch.addcmul(offset, value, scale)

    def unnormalize(self, value: torch.Tensor) -> torch.Tensor:
        scale, offset = self.affine_params(value)
        return (value - offset).div_(scale)


class LinearNormalizer(nn.ModuleDict):
    def __init__(self, shape_meta, modes):
        super().__init__()
        self.fitters = {}
        # Projection needs raw XYZ and calibration in the same coordinate system.
        identity_fields = CALIBRATED_POINT_CLOUD_FIELDS if "camera_intrinsic" in shape_meta else {"rgb"}
        for key, shape in shape_meta.items():
            mode = modes[key]
            if mode == "identity":
                if key == "action":
                    raise ValueError("action must use limits or mean_std")
                continue
            if key in identity_fields:
                raise ValueError(f"{key} must use identity")
            self.fitters[key] = {"limits": fit_limits, "mean_std": fit_mean_std}[mode]
            # Pool across cloud points while keeping separate statistics per channel.
            if key in POINT_CLOUD_FIELDS:
                shape = shape[-1:]
            self[key] = FieldNormalizer(torch.ones(shape), torch.zeros(shape))

    def normalize(self, observations):
        """Apply the learned affine transforms and pass identity fields through."""
        return {
            key: self[key].normalize(value) if key in self else value
            for key, value in observations.items()
        }

    def validate(self) -> None:
        for key, field in self.items():
            field.validate(key)
