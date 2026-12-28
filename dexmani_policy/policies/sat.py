"""SAT predicts one trajectory per action dimension with rectified flow."""

from typing import Any

from dexmani_policy.models.action.backbones.sat import SATBackbone
from dexmani_policy.models.action.denoising.flow import RectifiedFlow
from dexmani_policy.models.obs.point_tokens import ProjectedPointTokenizer
from dexmani_policy.policies.base import DenoisingPolicy

# (robot type, joint role) in simulator action order. Roles 57 to 64 extend SAT.
# fmt: off
XARM7_XHAND_JOINTS = (
    (10, 37), (10, 38), (10, 57), (10, 39), (10, 40), (10, 41), (10, 42),  # xArm7, J3 is the extra swivel
    (11, 58), (11, 3), (11, 4),  # Thumb base, MCP, IP
    (11, 9), (11, 8), (11, 11),  # Index abduction, MCP, PIP
    (11, 16), (11, 19),  # Middle
    (11, 24), (11, 27),  # Ring
    (11, 32), (11, 35),  # Little
)

PANDA_EEF_ALLEGRO_JOINTS = (
    (3, 59), (3, 60), (3, 61), (3, 62), (3, 63), (3, 64),  # Wrist XYZ and rotation vector
    (1, 10), (1, 8), (1, 11), (1, 12),  # Index
    (1, 18), (1, 16), (1, 19), (1, 20),  # Middle
    (1, 26), (1, 24), (1, 27), (1, 28),  # Ring
    (1, 2), (1, 0), (1, 3), (1, 4),  # Thumb
)
# fmt: on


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
        if action_dim != len(joints):
            raise ValueError("SAT actions must match the single-arm joint layout")

        self.obs_encoder = ProjectedPointTokenizer(
            n_obs_steps=n_obs_steps, hidden_dim=backbone["hidden_dim"], **encoder
        )

        model = SATBackbone(horizon=horizon, joints=joints, **backbone)
        self.action_decoder = RectifiedFlow(model, **decoder)
