"""Common physical action coordinates for policies and action VAEs."""

from collections.abc import Callable

import torch
from torch import nn

from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.rotation import rebase_eef_rotvec


class ActionModel(nn.Module):
    """Train a policy or temporal VAE on the same physical action windows."""

    action_decoder: nn.Module
    normalizer: LinearNormalizer
    supported_action_keys: tuple[str, ...]
    mask_action_padding = False
    teacher_inputs: Callable[[], dict[str, nn.Module]] | None = None
    decay_all_decoder_params = False

    def __init__(self, *, center_rotvec: bool) -> None:
        super().__init__()
        self.center_rotvec = center_rotvec

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return self.normalizer["action"].normalize(rebase_eef_rotvec(actions) if self.center_rotvec else actions)
