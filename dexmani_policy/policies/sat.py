"""SAT predicts one trajectory per action dimension with rectified flow."""

from typing import Any

from dexmani_policy.models.action.backbones.sat import PANDA_EEF_ALLEGRO_JOINTS, XARM7_XHAND_JOINTS, SATBackbone
from dexmani_policy.models.action.denoising.flow import RectifiedFlow
from dexmani_policy.models.obs.point_token import ProjectedPointTokenObsEncoder
from dexmani_policy.policies.base import DenoisingPolicy


class SATPolicy(DenoisingPolicy):
    """Predict the velocities of all joint trajectories from projected point tokens."""

    supported_action_keys = ("action", "action_rotvec")
    decay_all_decoder_params = True  # SAT applies AdamW decay to the whole action backbone.

    def __init__(
        self,
        horizon: int,
        n_obs_steps: int,
        action_dim: int,
        encoder: dict[str, Any],
        backbone: dict[str, Any],
        decoder: dict[str, Any],
        center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        joints = PANDA_EEF_ALLEGRO_JOINTS if encoder["state_key"] == "proprio" else XARM7_XHAND_JOINTS
        if (horizon, action_dim) != (16, len(joints)):
            raise ValueError("SAT requires horizon=16 and actions matching the single-arm layout")

        self.obs_encoder = ProjectedPointTokenObsEncoder(n_obs_steps, backbone["hidden_dim"], **encoder)
        action_backbone = SATBackbone(horizon=horizon, joints=joints, **backbone)
        self.action_decoder = RectifiedFlow(action_backbone, **decoder)
