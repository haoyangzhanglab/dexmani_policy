"""Frustum projection into the final RGB input; no occlusion inference."""

import torch

from dexmani_policy.common.image_util import resize_image_transform


@torch.no_grad()
def project_to_image(
    points: torch.Tensor,
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
    input_hw: tuple[int, int],
    image_hw: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project metric XYZ from the point frame to the OpenCV camera with the supplied extrinsics.

    Return FP32 grid coordinates [BT,N,2] and a frustum validity mask [BT,N].
    """
    height, width = image_hw
    with torch.autocast(device_type=points.device.type, enabled=False):
        points = points.float()
        transform = extrinsics.float()
        camera_intrinsics = intrinsics.float()
        image_affine = resize_image_transform(input_hw, image_hw, device=points.device)
        # Explicit FP32 products avoid TF32 rounding at image boundaries.
        camera = (points[:, :, None, :] * transform[..., None, :3, :3]).sum(-1)
        camera.add_(transform[..., None, :3, 3])

        homogeneous = (camera[..., None, :] * camera_intrinsics[..., None, :, :]).sum(-1)
        depth = camera[..., 2]
        denominator = homogeneous[..., 2:3]
        valid = (
            torch.isfinite(homogeneous).all(-1)
            & (depth > 1e-6)
            & (denominator[..., 0].abs() > 1e-6)
        )
        # Record validity before division overwrites the homogeneous coordinates.
        homogeneous[..., :2].div_(torch.where(valid[..., None], denominator, 1))
        denominator.fill_(1)
        pixels = (homogeneous[..., None, :] * image_affine[:2]).sum(-1)
        size = pixels.new_tensor((width, height))
        valid &= ((pixels >= -0.5) & (pixels < size - 0.5)).all(-1)
        grid = (pixels + 0.5).div_(size).mul_(2).sub_(1)
        # A valid pixel just inside the right edge can round to exactly +1.
        grid.clamp_(-1, 1 - torch.finfo(torch.float32).eps / 2)
        return torch.where(valid[..., None], grid, 0.0), valid
