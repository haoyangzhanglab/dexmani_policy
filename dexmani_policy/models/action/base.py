"""Common physical action coordinates for policies and action VAEs."""

from torch import Tensor, nn

from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.rotation import rebase_eef_rotvec


class ActionModel(nn.Module):
    """Map between physical actions and normalized training coordinates."""

    action_decoder: nn.Module
    normalizer: LinearNormalizer
    supported_action_keys: tuple[str, ...]
    mask_action_padding = False
    decay_all_decoder_params = False

    def __init__(self, *, center_rotvec: bool) -> None:
        super().__init__()
        self.center_rotvec = center_rotvec

    def encode_actions(self, actions: Tensor) -> Tensor:
        """Normalize actions in the coordinates used to fit the training statistics."""
        normalizer = self.normalizer["action"]
        if self.center_rotvec:
            actions = rebase_eef_rotvec(actions)
        return normalizer.normalize(actions)

    def decode_actions(self, actions: Tensor) -> Tensor:
        """Restore physical units and the robot's rotation reference."""
        actions = self.normalizer["action"].unnormalize(actions)
        return rebase_eef_rotvec(actions) if self.center_rotvec else actions
