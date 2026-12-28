"""Window-consistent image, point cloud and proprioceptive augmentation."""

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

Augmentation = tuple[str, slice, float, Callable[[NDArray[np.float32], np.random.RandomState], None]]

BT601_LUMA = (0.299, 0.587, 0.114)


def jitter_point_colors(
    rgb: NDArray[np.float32], rng: np.random.RandomState, *, brightness: float, contrast: float, saturation: float
) -> None:
    """Apply one set of color factors across the observation window."""
    if brightness:
        rgb += rng.uniform(-brightness, brightness)

    if contrast:
        factor = rng.uniform(max(0, 1 - contrast), 1 + contrast)
        mean = rgb.mean()
        rgb -= mean
        rgb *= factor
        rgb += mean

    if saturation:
        factor = rng.uniform(max(0, 1 - saturation), 1 + saturation)
        gray = rgb @ BT601_LUMA
        gray *= 1 - factor
        rgb *= factor
        rgb += gray[..., None]

    np.clip(rgb, 0, 1, out=rgb)


def add_noise(values: NDArray[np.float32], rng: np.random.RandomState, *, noise_std: float) -> None:
    """Add Gaussian noise clipped at two standard deviations in raw observation units."""
    if not noise_std:
        return
    limit = 2 * noise_std
    noise = rng.normal(0, noise_std, values.shape)
    np.clip(noise, -limit, limit, out=noise)
    values += noise.astype(values.dtype, copy=False)


def build_rgb_augmentation(
    brightness: float, contrast: float, saturation: float, hue: float, grayscale_prob: float, prob: float
) -> nn.Module | None:
    """Bind one torchvision transform for all batches of uint8 RGB windows."""
    jitter = any((brightness, contrast, saturation, hue))
    if not prob or not (jitter or grayscale_prob):
        return None

    from torchvision.transforms import v2

    operations: list[nn.Module] = [v2.ToDtype(torch.float32, scale=True)]
    if jitter:
        operations.append(v2.ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation, hue=hue))
    if grayscale_prob:
        operations.append(v2.RandomGrayscale(p=grayscale_prob))
    operations.append(v2.ToDtype(torch.uint8, scale=True))
    return v2.Compose(operations) if prob == 1 else v2.RandomApply(operations, p=prob)


def build_augmentations(
    frame_shapes: dict[str, tuple[int, ...]], *, pc: dict[str, Any] | None = None, state: dict[str, Any] | None = None
) -> list[Augmentation]:
    """Bind in-place transforms once, in the order used to draw their random numbers."""
    pc = pc or {}
    state = state or {}
    operations = (
        ("point_cloud", slice(3), add_noise, pc.get("coord_noise")),
        ("point_cloud", slice(-3, None), jitter_point_colors, pc.get("color")),
        ("joint_state", slice(None), add_noise, state.get("noise")),
    )

    augmentations: list[Augmentation] = []
    for field, channels, transform, options in operations:
        if not options or not options["prob"]:
            continue

        transform_kwargs = options.copy()
        prob = transform_kwargs.pop("prob")
        if not 0 <= prob <= 1:
            raise ValueError("Augmentation probability must be in [0,1]")
        if transform is jitter_point_colors and frame_shapes[field][-1] < 6:
            raise ValueError("Point color augmentation requires XYZRGB channels")

        augmentations.append((field, channels, prob, partial(transform, **transform_kwargs)))
    return augmentations


def augment_windows(batch: dict[str, NDArray[Any]], augmentations: list[Augmentation], seeds: Sequence[int]) -> None:
    """Each gathered window is writable and has its own RNG stream, even after resume."""
    rng = np.random.RandomState(0)
    field_views = [
        (batch[key][..., channels], probability, transform) for key, channels, probability, transform in augmentations
    ]

    for window_index, seed in enumerate(seeds):
        # RandomState accepts 32-bit words. Keep both halves of the window seed.
        rng.seed([seed & 0xFFFFFFFF, seed >> 32])
        for values, probability, transform in field_views:
            if rng.random() < probability:
                transform(values[window_index], rng)
