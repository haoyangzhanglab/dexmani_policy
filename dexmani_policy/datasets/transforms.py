import numpy as np
import torch

BT601_LUMA = (0.299, 0.587, 0.114)


def _noise_parameters(noise_std, clip_range):
    std = float(noise_std)
    limit = 2.0 * std if clip_range is None else float(clip_range)
    if not np.isfinite((std, limit)).all() or min(std, limit) < 0:
        raise ValueError("noise_std/clip_range must be finite and non-negative")
    return std, limit


def clipped_gaussian_noise(shape, std, clip_range, dtype):
    noise = np.random.normal(0, std, shape)
    np.clip(noise, -clip_range, clip_range, out=noise)
    return noise.astype(dtype, copy=False)


def sample_range(bounds):
    return bounds[0] if bounds[0] == bounds[1] else np.random.uniform(*bounds)


def _validate_color_strengths(*strengths):
    if any(not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0 for value in strengths):
        raise ValueError("color strengths must be finite non-negative scalars")


class Augmentation:
    """In-place transform; the dataset applies probability gating to owned sample arrays."""

    def __init__(self, prob=1.0):
        if not 0 <= prob <= 1:
            raise ValueError("augmentation probability must be finite in [0,1]")
        self.prob = prob

    def augment(self, x):
        raise NotImplementedError


class PointColorJitter(Augmentation):
    """Additive brightness and shared contrast and saturation on the last RGB channels."""

    def __init__(self, brightness=0.125, contrast=0.5, saturation=0.5, prob=1.0):
        super().__init__(prob=prob)
        _validate_color_strengths(brightness, contrast, saturation)
        self.brightness = (-brightness, brightness)
        self.contrast = (max(0.0, 1.0 - contrast), 1.0 + contrast)
        self.saturation = (max(0.0, 1.0 - saturation), 1.0 + saturation)

    def augment(self, x):
        # Pack the interleaved RGB channels once for the repeated arithmetic passes.
        target = x[..., -3:]
        rgb = target.copy()
        delta = sample_range(self.brightness)
        if delta != 0:
            rgb += delta
        contrast = sample_range(self.contrast)
        if contrast != 1:
            mean = rgb.mean()
            rgb -= mean
            rgb *= contrast
            rgb += mean
        saturation = sample_range(self.saturation)
        if saturation != 1:
            gray = rgb @ BT601_LUMA
            gray *= 1.0 - saturation
            rgb *= saturation
            rgb += gray[..., None]
        np.clip(rgb, 0.0, 1.0, out=target)


class PointDropout(Augmentation):
    """Replace dropped rows with the first point, sampling a dropout ratio per frame."""

    def __init__(self, max_dropout_ratio=0.8, prob=1.0):
        if not 0 <= max_dropout_ratio <= 1:
            raise ValueError("max_dropout_ratio must be between 0 and 1")
        super().__init__(prob=prob)
        self.max_dropout_ratio = float(max_dropout_ratio)

    def augment(self, x):
        if self.max_dropout_ratio <= 0:
            return

        for frame in x:
            ratio = self.max_dropout_ratio * np.random.random()
            drop_mask = np.random.random(len(frame)) <= ratio
            # If the replacement is the origin, retain one nonzero XYZ so the augmented frame remains usable.
            if not frame[0, :3].any() and not frame[~drop_mask, :3].any():
                drop_mask[frame[:, :3].any(axis=1).argmax()] = False
            frame[drop_mask] = frame[0]


class PointCoordinateNoise(Augmentation):
    """Clipped Gaussian noise on all XYZ coordinates, in raw coordinate units."""

    def __init__(self, noise_std=0.002, clip_range=None, prob=1.0):
        super().__init__(prob=prob)
        self.noise_std, self.clip_range = _noise_parameters(noise_std, clip_range)

    def augment(self, x):
        if self.noise_std <= 0:
            return

        xyz = x[..., :3]
        xyz += clipped_gaussian_noise(xyz.shape, self.noise_std, self.clip_range, x.dtype)


class StateNoise(Augmentation):
    """Noise is applied in raw state units."""

    def __init__(self, noise_std=0.0002, clip_range=None, prob=1.0):
        super().__init__(prob=prob)
        self.noise_std, self.clip_range = _noise_parameters(noise_std, clip_range)

    def augment(self, x):
        x += clipped_gaussian_noise(x.shape, self.noise_std, self.clip_range, x.dtype)


class ImageAugmentation:
    """Apply color jitter and grayscale to a uint8 TCHW window with shared parameters."""

    def __init__(
        self,
        brightness=0.6,
        contrast=0.3,
        saturation=0.3,
        hue=0.08,
        grayscale_prob=0.2,
        prob=1.0,
    ):
        from torchvision.transforms import v2

        _validate_color_strengths(brightness, contrast, saturation, hue)
        if not (0 <= grayscale_prob <= 1 and 0 <= prob <= 1):
            raise ValueError("RGB augmentation probabilities must be finite in [0,1]")
        operations = []
        if any((brightness, contrast, saturation, hue)):
            operations.append(v2.ColorJitter(
                brightness=brightness, contrast=contrast, saturation=saturation, hue=hue,
            ))
        if grayscale_prob > 0:
            operations.append(v2.RandomGrayscale(p=grayscale_prob))
        if operations and prob > 0:
            operations = [v2.ToDtype(torch.float32, scale=True), *operations, v2.ToDtype(torch.uint8, scale=True)]
            self.transform = v2.Compose(operations) if prob == 1 else v2.RandomApply(operations, p=prob)
        else:
            self.transform = torch.nn.Identity()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.transform(x)


# NumPy transforms run in this order before RGB processing.
AUGMENTATION_SPECS = (
    ("pc", PointCoordinateNoise, "coord_noise", "point_cloud"),
    ("pc", PointColorJitter, "color", "point_cloud"),
    ("pc", PointDropout, "dropout", "point_cloud"),
    ("state", StateNoise, "noise", "joint_state"),
)
