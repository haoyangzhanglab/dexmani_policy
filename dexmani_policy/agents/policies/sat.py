import torch
from torch import nn

from dexmani_policy.agents.backbones.sat import PANDA_EEF_ALLEGRO_JOINTS, XARM7_XHAND_JOINTS, SATBackbone
from dexmani_policy.agents.decoders.flow_matching import RectifiedFlow
from dexmani_policy.agents.encoders.pointcloud.pointnet import GlobalPointNet
from dexmani_policy.agents.encoders.rgb_point import RGBPointEncoder
from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.common.observations import CALIBRATED_POINT_CLOUD_FIELDS


class SAT(Policy):
    required_identity_fields = CALIBRATED_POINT_CLOUD_FIELDS
    supported_action_keys = ("action", "action_rotvec")
    decay_all_decoder_params = True  # SAT applies AdamW decay to the whole action backbone.

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        joints = PANDA_EEF_ALLEGRO_JOINTS if encoder["state_key"] == "proprio" else XARM7_XHAND_JOINTS
        if (horizon, action_dim) != (16, len(joints)):
            raise ValueError("SAT requires horizon=16 and actions matching the single-arm layout")

        obs_encoder = SATEncoder(n_obs_steps=n_obs_steps, out_dim=backbone["hidden_dim"], **encoder)
        model = SATBackbone(horizon=horizon, joints=joints, **backbone)
        action_decoder = RectifiedFlow(model, **decoder)
        super().__init__(obs_encoder, action_decoder, horizon, n_obs_steps, center_rotvec=center_rotvec)


class SATEncoder(nn.Module):
    """Adapt frame-major RGB-3D tokens to SAT's observation context."""

    def __init__(self, n_obs_steps, out_dim, global_scene_token, **rgb_point) -> None:
        super().__init__()
        self.encoder = RGBPointEncoder(n_obs_steps=n_obs_steps, **rgb_point)
        self.projection = nn.Linear(self.encoder.out_dim, out_dim)
        self.frame_embedding = nn.Parameter(torch.zeros(1, n_obs_steps, 1, out_dim))
        self.scene_pointnet = GlobalPointNet(3, out_dim) if global_scene_token else None

    @property
    def rgb_encoder(self):
        return self.encoder.rgb_encoder

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = self.projection(self.encoder(obs))
        frames = tokens.unflatten(1, (self.encoder.n_obs_steps, -1))
        if self.scene_pointnet is not None:
            scene = self.scene_pointnet(obs["point_cloud"][..., :3])
            scene = scene.unflatten(0, (frames.shape[0], self.encoder.n_obs_steps))
            frames = torch.cat((scene.unsqueeze(2), frames), dim=2)
        return (frames + self.frame_embedding.to(tokens.dtype)).flatten(1, 2)
