"""CordViP diffusion conditioned on hand-object interactions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch import nn

from dexmani_policy.common.io import load_checkpoint, module_state
from dexmani_policy.models.action.backbones.unet1d import ConditionalUnet1D
from dexmani_policy.models.action.denoising.diffusion import DiffusionDecoder
from dexmani_policy.models.obs.cordvip import CordViPEncoder
from dexmani_policy.policies.base import DenoisingPolicy
from dexmani_policy.training.initialization import initialize_policy

if TYPE_CHECKING:
    from dexmani_policy.datasets.demo import DemoDataset


class CordViPPolicy(DenoisingPolicy):
    """Condition a temporal U-Net on single-arm xArm and XHand interactions."""

    supports_rtc = True
    supported_action_keys = ("action",)
    decay_all_encoder_params = True
    decay_all_decoder_params = True

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int, backbone: dict[str, Any], decoder: dict[str, Any]
    ) -> None:
        if action_dim != 19:
            raise ValueError("CordViP uses arm7+hand12 actions")
        super().__init__(horizon, n_obs_steps)

        self.obs_encoder = CordViPEncoder(n_obs_steps)

        model = ConditionalUnet1D(
            horizon=horizon, input_dim=action_dim, context_dim=self.obs_encoder.out_dim, **backbone
        )
        self.action_decoder = DiffusionDecoder(model, **decoder)


def initialize_cordvip(cfg: dict[str, Any], dataset: DemoDataset) -> nn.Module:
    """Reuse the encoder and its input normalization only for matching training data."""
    source = cfg["initialization"]["encoder"]
    if source is None:
        return initialize_policy(cfg, dataset)

    prior = load_checkpoint(source)
    dataset.check_sources(prior["task_name"], prior["episodes"])
    cfg["pretraining"] = prior["pretraining"]
    if prior["annotations"] != cfg["training_windows"].get("annotations", {}):
        raise ValueError("CordViP object annotations changed. Use the same Zarr for both stages.")

    processing = cfg["data_processing"]
    inherited = {}
    for key in dataset.sensor_modalities:
        if prior["data_processing"].get(key) != processing.get(key):
            raise ValueError(f"CordViP encoder and policy dataset differ in {key} preprocessing")
        cfg["normalization"][key] = prior["normalization"][key]
        inherited[key] = module_state(prior["normalizer_state"], key)

    model = initialize_policy(cfg, dataset, inherited=inherited)
    model.obs_encoder.load_state_dict(prior["encoder_state"])
    return model
