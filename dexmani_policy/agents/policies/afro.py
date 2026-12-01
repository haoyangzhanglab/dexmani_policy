from __future__ import annotations

from dexmani_policy.agents.action_decoders.backbones.unet1d import ConditionalUNet1D
from dexmani_policy.agents.action_decoders.diffusion import Diffusion
from dexmani_policy.agents.policies.diffusion import DiffusionPolicy
from dexmani_policy.agents.policies.dp3 import DP3Encoder


class AFRO(DiffusionPolicy):
    supports_rtc = True
    supported_action_keys = ("action",)

    @classmethod
    def build_for_training(cls, cfg, dataset, field_dims, *, checkpoint=None):
        from dexmani_policy.training.initialization import create_policy, initialize_policy, load_encoder_prior

        model = create_policy(cfg, dataset, checkpoint=checkpoint)
        state, fields = None, ()
        if checkpoint is None and cfg.initialization.encoder is not None:
            state, fields = load_encoder_prior(cfg, model.obs_encoder.pc_encoder, ("point_cloud",))
        return initialize_policy(
            model, cfg, dataset, field_dims, checkpoint=checkpoint, pretrained_state=state, inherited_fields=fields,
        )

    def __init__(
        self,
        horizon: int = 16,
        n_obs_steps: int = 2,
        n_action_steps: int = 8,
        action_dim: int = 19,
        freeze_visual: bool = True,
        down_dims: tuple[int, ...] = (256, 512, 1024),
        diffusion_step_embed_dim: int = 256,
        kernel_size: int = 5,
        n_groups: int = 8,
        cond_predict_scale: bool = True,
        num_training_steps: int = 100,
        num_inference_steps: int = 10,
        prediction_type: str = "sample",
        clip_sample: bool = True,
        action_repeat: int = 1,
    ) -> None:
        if action_dim != 19:
            raise ValueError("AFRO uses XYZ and arm7+hand12 state/actions")

        obs_encoder = DP3Encoder(
            encoder_type="dp3", pc_dim=3, pc_out_dim=64, state_dim=19, state_key="joint_state",
            num_points=1024, n_obs_steps=n_obs_steps, fps_random_config={"use_random": False},
        )
        obs_encoder.pc_encoder.requires_grad_(not freeze_visual)

        backbone = ConditionalUNet1D(
            action_dim, obs_encoder.out_dim, diffusion_step_embed_dim,
            down_dims, kernel_size, n_groups, cond_predict_scale, horizon=horizon,
        )

        decoder = Diffusion(
            backbone, num_training_steps, num_inference_steps, prediction_type, clip_sample,
            action_repeat=action_repeat,
        )

        super().__init__(obs_encoder, decoder, horizon, n_obs_steps, n_action_steps, action_dim)
