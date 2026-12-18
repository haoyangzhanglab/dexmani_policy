from collections.abc import Callable
from functools import partial
from types import ModuleType

import numpy as np
import torch

from dexmani_policy.common.observations import CALIBRATED_POINT_CLOUD_FIELDS

BT601_LUMA = (0.299, 0.587, 0.114)


def jitter_point_colors(points, rng, *, brightness, contrast, saturation):
    """Apply one set of color factors across the observation window."""
    rgb = points[..., -3:].copy()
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
    np.clip(rgb, 0, 1, out=points[..., -3:])


def add_noise(values, rng, *, noise_std):
    """Add Gaussian noise clipped at two standard deviations in raw observation units."""
    limit = 2 * noise_std
    noise = rng.normal(0, noise_std, values.shape)
    np.clip(noise, -limit, limit, out=noise)
    values += noise.astype(values.dtype, copy=False)


def jitter_xyz(points, rng, *, noise_std):
    if noise_std:
        add_noise(points[..., :3], rng, noise_std=noise_std)


def build_rgb_augmentation(brightness, contrast, saturation, hue, grayscale_prob, prob) -> Callable | None:
    """Bind one torchvision transform for all batches of uint8 RGB windows."""
    if not prob:
        return None
    jitter = any((brightness, contrast, saturation, hue))
    if not (jitter or grayscale_prob):
        raise ValueError("Set a color augmentation strength or disable dataset.rgb_color_aug with prob=0")

    from torchvision.transforms import v2

    operations: list[torch.nn.Module] = [v2.ToDtype(torch.float32, scale=True)]
    if jitter:
        operations.append(v2.ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation, hue=hue))
    if grayscale_prob:
        operations.append(v2.RandomGrayscale(p=grayscale_prob))
    operations.append(v2.ToDtype(torch.uint8, scale=True))
    transform = v2.Compose(operations) if prob == 1 else v2.RandomApply(operations, p=prob)
    return partial(augment_rgb_windows, transform)


def augment_rgb_windows(transform, rgb, seeds):
    """Draw one set of color factors per TCHW window."""
    with torch.random.fork_rng(devices=[], enabled=seeds[0] is not None):
        for window, seed in zip(rgb, seeds, strict=True):
            if seed is not None:
                torch.default_generator.manual_seed(seed)
            window.copy_(transform(window))


def build_augmentations(frame_shapes, *, pc=None, state=None):
    """Bind in-place transforms once, in the order used to draw their random numbers."""
    pc = pc or {}
    state = state or {}
    operations: list[tuple[str, Callable, dict | None]] = [
        ("point_cloud", jitter_xyz, pc.get("coord_noise")),
        ("point_cloud", jitter_point_colors, pc.get("color")),
        ("joint_state", add_noise, state.get("noise")),
    ]
    augmentations = []
    for field, transform, options in operations:
        if not options:
            continue
        kwargs = dict(options)
        prob = kwargs.pop("prob", 1.0)
        if not 0 <= prob <= 1:
            raise ValueError("Augmentation probability must be in [0,1]")
        if not prob:
            continue
        shape = frame_shapes[field]
        if any(v is not None and not 0 <= v < np.inf for v in kwargs.values()):
            raise ValueError(f"Invalid augmentation strength for {field}: {kwargs}")
        if transform is jitter_point_colors and shape[-1] < 6:
            raise ValueError("Point color augmentation requires XYZRGB channels")
        if transform is jitter_xyz and kwargs["noise_std"] and CALIBRATED_POINT_CLOUD_FIELDS.issubset(frame_shapes):
            raise ValueError("Calibrated RGB/point clouds cannot use independent XYZ coordinate noise")
        augmentations.append((field, prob, partial(transform, **kwargs)))
    return augmentations


def augment_windows(batch, augmentations, seeds):
    """Each gathered window is writable and has its own RNG stream, even after resume."""
    rng: ModuleType | np.random.RandomState = np.random if seeds[0] is None else np.random.RandomState(0)
    for i, seed in enumerate(seeds):
        if seed is not None:
            rng.seed([seed & 0xFFFFFFFF, seed >> 32])
        for field, probability, transform in augmentations:
            if rng.random() < probability:
                transform(batch[field][i], rng)
