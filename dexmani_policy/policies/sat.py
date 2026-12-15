"""SAT predicts one trajectory per action dimension with rectified flow."""

import torch
from torch import nn

from dexmani_policy.common.observations import CALIBRATED_POINT_CLOUD_FIELDS
from dexmani_policy.models.action.backbones.sat import PANDA_EEF_ALLEGRO_JOINTS, XARM7_XHAND_JOINTS, SATBackbone
from dexmani_policy.models.action.denoising.flow import RectifiedFlow
from dexmani_policy.models.obs.fusion.rgb_point import RGBPointObsEncoder
from dexmani_policy.models.obs.pointcloud.pointnet import GlobalPointNetEncoder
from dexmani_policy.policies.base import DenoisingPolicy


class SATObsEncoder(nn.Module):
    """Adapt frame-major RGB-3D tokens to SAT's observation context."""

    def __init__(self, n_obs_steps, out_dim, global_scene_token, **rgb_point) -> None:
        super().__init__()
        self.encoder = RGBPointObsEncoder(n_obs_steps=n_obs_steps, **rgb_point)
        self.projection = nn.Linear(self.encoder.out_dim, out_dim)
        self.frame_embedding = nn.Parameter(torch.zeros(1, n_obs_steps, 1, out_dim))
        self.scene_pointnet = GlobalPointNetEncoder(3, out_dim) if global_scene_token else None

    @property
    def rgb_encoder(self):
        return self.encoder.rgb_encoder

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        obs_tokens = self.projection(self.encoder.encode_frames(obs))
        frame_embedding = self.frame_embedding.to(obs_tokens.dtype)
        if self.scene_pointnet is not None:
            scene = self.scene_pointnet(obs["point_cloud"][..., :3])
            scene = scene.unflatten(0, obs_tokens.shape[:2])
            obs_tokens = torch.cat((scene.unsqueeze(2), obs_tokens), dim=2)
        return (obs_tokens + frame_embedding).flatten(1, 2)


class SATPolicy(DenoisingPolicy):
    supported_action_keys = ("action", "action_rotvec")
    required_identity_fields = CALIBRATED_POINT_CLOUD_FIELDS
    decay_all_decoder_params = True  # SAT applies AdamW decay to the whole action backbone.

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        joints = PANDA_EEF_ALLEGRO_JOINTS if encoder["state_key"] == "proprio" else XARM7_XHAND_JOINTS
        if (horizon, action_dim) != (16, len(joints)):
            raise ValueError("SAT requires horizon=16 and actions matching the single-arm layout")

        self.obs_encoder = SATObsEncoder(n_obs_steps=n_obs_steps, out_dim=backbone["hidden_dim"], **encoder)
        action_backbone = SATBackbone(horizon=horizon, joints=joints, **backbone)
        self.action_decoder = RectifiedFlow(action_backbone, **decoder)

    def compute_loss(self, batch: dict):
        cond = self.encode_obs(batch["obs"])
        normalized_actions = self.normalize_actions(batch["action"])
        return self.action_decoder.compute_loss(cond, normalized_actions)
