"""Diffusion Policy with RGB and proprioception."""

from dexmani_policy.models.obs.encoders.global_cond import RGBStateEncoder
from dexmani_policy.policies.families import UNetDiffusionPolicy


class DiffusionPolicy(UNetDiffusionPolicy):
    """Condition action diffusion on RGB and proprioceptive history."""

    encoder_cls = RGBStateEncoder

    def prepare_for_inference(self) -> None:
        self.obs_encoder.rgb_encoder.prepare_for_inference()
