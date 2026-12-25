"""DexJoCo wrist orientations in wxyz quaternions and rotation vectors."""

import torch


def quaternion_to_rotvec(quaternion: torch.Tensor) -> torch.Tensor:
    """Convert batched wxyz quaternions to principal rotation vectors."""
    quat = quaternion.float()
    quat = quat / quat.norm(dim=-1, keepdim=True)
    w, xyz = quat[..., :1], quat[..., 1:]
    # DexJoCo exports SciPy's principal rotvec: at pi, the first nonzero axis is positive.
    first_axis = (xyz != 0).int().argmax(-1, keepdim=True)
    sign_ref = torch.where(w == 0, xyz.gather(-1, first_axis), w)
    xyz = torch.where(sign_ref < 0, -xyz, xyz)
    half_angle = torch.atan2(xyz.norm(dim=-1, keepdim=True), w.abs())
    return xyz * (2 / torch.sinc(half_angle / torch.pi))


def rebase_eef_rotvec(actions: torch.Tensor) -> torch.Tensor:
    """Change the rotation reference by Rx(pi), its own inverse in SO(3)."""
    arms = actions.unflatten(-1, (actions.shape[-1] // 22, 22))
    rotvec = arms[..., 3:6].float()
    half_angle = 0.5 * rotvec.norm(dim=-1, keepdim=True)
    x, y, z = (0.5 * torch.sinc(half_angle / torch.pi) * rotvec).split(1, dim=-1)
    # Left multiplication by the reference sends (w, x, y, z) to (-x, w, -z, y).
    vector = torch.cat((half_angle.cos(), -z, y), dim=-1)
    half_angle = torch.atan2(vector.norm(dim=-1, keepdim=True), x.abs())
    gain = 2 / torch.sinc(half_angle / torch.pi)
    rotvec = torch.where(x > 0, -gain, gain) * vector
    return torch.cat((arms[..., :3], rotvec, arms[..., 6:]), dim=-1).flatten(-2)
