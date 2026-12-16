"""LDP-inspired conditional VAE targets for the same rectified flow as cola_flow."""

from dexmani_policy.models.obs.fusion.point_state import PointStateObsEncoder
from dexmani_policy.policies.cola_flow import CoLAFlowPolicy


class LDPFlowPolicy(CoLAFlowPolicy):
    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, vae: dict, vae_encoder: dict, center_rotvec: bool = False,
    ) -> None:
        condition_encoder = PointStateObsEncoder(n_obs_steps=n_obs_steps, state_dim=encoder["state_dim"], **vae_encoder)
        super().__init__(
            horizon, n_obs_steps, action_dim, encoder, backbone, decoder,
            vae=dict(vae, condition_dim=condition_encoder.out_dim), center_rotvec=center_rotvec,
        )
        self.vae_encoder = condition_encoder.requires_grad_(False).eval()

    def forward(self, batch: dict, **loss_inputs):
        frames = self.preprocess_obs(batch["obs"])
        latents = self.encode_actions(batch["action"], frames)
        cond = self.obs_encoder(frames)
        return self.action_decoder(cond, latents, **loss_inputs)
