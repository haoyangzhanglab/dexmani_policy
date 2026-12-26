"""Shared U-Net diffusion and DiT-X consistency flow policies."""

from typing import Any

from torch import nn

from dexmani_policy.policies.base import DenoisingPolicy


class UNetDiffusionPolicy(DenoisingPolicy):
    """Condition a temporal U-Net on one global vector per observation history."""

    encoder_cls: type[nn.Module]
    supported_action_keys: tuple[str, ...] = ("action", "action_ee", "action_rotvec")
    supports_rtc = True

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
        from dexmani_policy.models.action.backbones.unet1d import ConditionalUnet1D
        from dexmani_policy.models.action.denoising.diffusion import DiffusionDecoder

        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        self.obs_encoder = self.encoder_cls(n_obs_steps=n_obs_steps, **encoder)
        model = ConditionalUnet1D(
            horizon=horizon, input_dim=action_dim, context_dim=self.obs_encoder.out_dim, **backbone
        )
        self.action_decoder = DiffusionDecoder(model, **decoder)


class ConsistencyFlowPolicy(DenoisingPolicy):
    """Train a two-time velocity field on frame-major tokens with an EMA teacher."""

    encoder_cls: type[nn.Module]
    supported_action_keys: tuple[str, ...] = ("action", "action_ee", "action_rotvec")
    supports_rtc = True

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
        from dexmani_policy.models.action.backbones.ditx import ConsistencyDiTX
        from dexmani_policy.models.action.denoising.consistency import ConsistencyFlow

        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        self.obs_encoder = self.encoder_cls(n_obs_steps=n_obs_steps, **encoder)
        model = ConsistencyDiTX(
            horizon=horizon,
            action_dim=action_dim,
            n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim,
            **backbone,
        )
        self.action_decoder = ConsistencyFlow(model, **decoder)

    def teacher_inputs(self) -> dict[str, nn.Module]:
        """Reuse student observations and query only the EMA velocity field."""
        return {"ema_model": self.action_decoder.model}
