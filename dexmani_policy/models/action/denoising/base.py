"""Batch and sampling conventions shared by action denoisers."""

from torch import nn

from dexmani_policy.common.validation import positive_int


class ActionDenoiser(nn.Module):
    def __init__(self, model: nn.Module, num_inference_steps: int, action_repeat: int):
        super().__init__()
        self.model = model
        self.num_inference_steps = positive_int(num_inference_steps, "num_inference_steps")
        self.action_repeat = positive_int(action_repeat, "action_repeat")

    def repeat_actions(self, cond, actions):
        """Draw independent noise per repeat while keeping one context per observation."""
        # After repetition, divisibility alone cannot identify misaligned observations.
        if cond.shape[0] != actions.shape[0]:
            raise ValueError(f"Observation and action batch sizes differ: {cond.shape[0]} vs {actions.shape[0]}")
        return actions if self.action_repeat == 1 else actions.repeat_interleave(self.action_repeat, dim=0)
