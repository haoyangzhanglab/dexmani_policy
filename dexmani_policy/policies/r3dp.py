"""Single-view R3DP with a frozen temporal encoder and a joint-action diffusion policy."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from torch import Tensor

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.common.io import load_checkpoint, module_state
from dexmani_policy.common.validation import positive_int
from dexmani_policy.models.action.backbones.unet1d import ConditionalUnet1D
from dexmani_policy.models.action.denoising.diffusion import DiffusionDecoder
from dexmani_policy.models.obs.r3dp import R3DPObsEncoder
from dexmani_policy.models.obs.rgb.r3dp import TFPNet, VGGTTeacher
from dexmani_policy.policies.base import DenoisingPolicy
from dexmani_policy.training.initialization import initialize_policy
from dexmani_policy.training.pretrain import pretraining_config

if TYPE_CHECKING:
    from dexmani_policy.datasets.demo import DemoDataset


class R3DPPolicy(DenoisingPolicy):
    """Predict action chunks from propagated geometry, current RGB and joint state."""

    supported_action_keys = ("action",)
    episode_state: tuple[int, Tensor] | None

    def __init__(
        self,
        horizon: int,
        n_obs_steps: int,
        action_dim: int,
        encoder: dict[str, Any],
        backbone: dict[str, Any],
        decoder: dict[str, Any],
    ) -> None:
        super().__init__(horizon, n_obs_steps)
        if n_obs_steps != 1:
            raise ValueError("R3DP requires one observation per action window")
        self.state_key = encoder["state_key"]
        self.rgb = encoder["rgb"]
        self.refresh_interval = positive_int(encoder["refresh_interval"], "refresh_interval")
        self.tfpnet = TFPNet(self.rgb["image_size"], encoder["mlp_ratio"]).requires_grad_(False).eval()
        self.obs_encoder = R3DPObsEncoder(self.rgb["image_size"], encoder["state_dim"])
        unet = ConditionalUnet1D(
            horizon=horizon, input_dim=action_dim, context_dim=self.obs_encoder.out_dim, **backbone
        )
        self.action_decoder = DiffusionDecoder(unet, **decoder)

    def train(self, mode: bool = True) -> R3DPPolicy:
        super().train(mode)
        self.tfpnet.eval()
        return self

    def prepare_for_inference(self) -> None:
        self.teacher = VGGTTeacher(self.rgb, self.tfpnet.special_tokens.device)

    def encode_obs(self, obs_dict: dict[str, Tensor]) -> Tensor:
        obs = self.normalizer.normalize(obs_dict)
        rgb = obs["rgb"].squeeze(1)
        history = obs.get("history")
        if history is not None:
            # Each training group has its own initial anchor, independent of other groups and batches.
            sequence = rgb.unflatten(0, (len(history), -1))
            geometry = self.tfpnet(sequence, history.float()).flatten(0, 1)
        else:
            geometry = obs["geometry"]
        return self.obs_encoder(rgb, geometry, obs[self.state_key].squeeze(1))

    def predict_step(self, obs_dict: dict[str, Tensor], **sampling: Any) -> tuple[Tensor, tuple[int, Tensor]]:
        rgb = obs_dict["rgb"]
        step, history = self.episode_state or (0, None)
        if step % self.refresh_interval == 0:
            history = self.teacher(rgb[:, 0])
        # Keyframes also pass through TFPNet. The online recurrence retains special tokens.
        geometry = self.tfpnet(rgb, history)[:, 0]
        actions = super().predict_action(dict(obs_dict, geometry=geometry), **sampling)
        return actions, (step + 1, geometry)

    def predict_action(self, obs_dict: dict[str, Tensor], **sampling: Any) -> Tensor:
        actions, self.episode_state = self.predict_step(obs_dict, **sampling)
        return actions


def simulation_lengths(episodes: list[list[int]]) -> list[tuple[int, int]]:
    # Reordering demonstrations changes their absolute offsets in the Zarr.
    return sorted((seed, stop - start) for seed, start, stop in episodes)


def initialize_r3dp(cfg: dict[str, Any], dataset: DemoDataset) -> R3DPPolicy:
    """Inherit the completed propagator and bind its training settings to the policy checkpoint."""
    checkpoint = load_checkpoint(cfg["initialization"]["encoder"])
    saved = checkpoint["effective_config"]
    if checkpoint["global_step"] != saved["training"]["total_steps"]:
        raise ValueError("R3DP requires a completed TFPNet checkpoint")

    prior_episodes = saved["training_windows"]["episodes"]
    episodes = cfg["training_windows"]["episodes"]
    dataset.check_sources(saved["task_name"], prior_episodes)
    validate_control_dt(cfg["control_dt_s"], saved["control_dt_s"])
    if not dataset.episode_store.is_real and simulation_lengths(episodes) != simulation_lengths(prior_episodes):
        raise ValueError("TFPNet and policy require matching demonstration lengths per seed")

    encoder = cfg["policy"]["encoder"]
    if (
        encoder["rgb"] != saved["policy"]["encoder"]["rgb"]
        or cfg["shape_meta"]["rgb"] != saved["shape_meta"]["rgb"]
        or cfg["data_processing"].get("rgb") != saved["data_processing"].get("rgb")
    ):
        raise ValueError("TFPNet and policy require identical RGB input and VGGT settings")
    if cfg["n_action_steps"] != saved["n_action_steps"]:
        raise ValueError("R3DP window stride must match the TFPNet maximum frame gap")

    encoder["mlp_ratio"] = saved["model"]["mlp_ratio"]
    cfg["pretraining"] = pretraining_config(
        saved, model=saved["model"], history_steps=saved["dataset"]["history_steps"]
    )
    policy = cast(R3DPPolicy, initialize_policy(cfg, dataset))
    policy.tfpnet.load_state_dict(module_state(checkpoint["model_state"], "tfpnet"))
    return policy
