"""Diffusion Policy with RGB and proprioception."""

from dexmani_policy.models.obs.global_condition import RGBStateObsEncoder
from dexmani_policy.policies.components import UNetDiffusionPolicy


class DiffusionPolicy(UNetDiffusionPolicy):
    """Condition action diffusion on RGB and proprioceptive history."""

    encoder_cls = RGBStateObsEncoder

    def load_pretrained_rgb(self, source: str) -> None:
        """Initialize the vision backbone after all randomly initialized layers exist."""
        self.obs_encoder.rgb_encoder.load_pretrained(source)

    def prepare_for_inference(self) -> None:
        self.obs_encoder.rgb_encoder.prepare_for_inference()
