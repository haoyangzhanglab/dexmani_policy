from __future__ import annotations

from typing import Literal

import torch
from omegaconf import open_dict

from dexmani_policy.agents.action_decoders.ditx_flow import build_ditx_flow
from dexmani_policy.agents.hand_prior.codebook import HandStateCodebook, load_codebook
from dexmani_policy.agents.obs_encoder.rgb_point import RGBPointObservationEncoder
from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.common.normalizer import FieldNormalizer


class DQRISE(Policy):
    required_identity_fields = frozenset({"point_cloud", "camera_intrinsic", "camera_extrinsic"})
    supported_action_keys = ("action",)
    arm_dim = 7
    hand_dim = 12
    decoder_action_dim = arm_dim + 1

    @classmethod
    def prepare_warm_start_config(cls, cfg, saved_agent) -> None:
        if cfg.initialization.codebook is not None:
            raise ValueError("Omit initialization.codebook when loading the table from initialization.policy")
        with open_dict(cfg.agent):
            cfg.agent.num_codes = saved_agent["num_codes"]

    @classmethod
    def build_for_training(cls, cfg, dataset, field_dims):
        from dexmani_policy.training.data import fit_observation_normalizer
        from dexmani_policy.training.initialization import create_policy

        source = cfg.initialization.codebook
        if source is None:
            raise ValueError("Fresh DQ-RISE training requires initialization.codebook")
        store = dataset.episode_store
        poses, hand_scale, hand_offset = load_codebook(
            source, hand_dim=cls.hand_dim, task_name=cfg.task_name,
            train_sources=store.source_groups(dataset.train_mask),
            val_sources=store.source_groups(dataset.val_mask),
        )
        with open_dict(cfg.agent):
            cfg.agent.num_codes = poses.shape[0]
        model = create_policy(cfg)
        model.hand_codebook.hand_prototypes.copy_(poses)
        model.configure_normalizer(field_dims, cfg.normalization)
        normalizer = model.normalizer
        fit_observation_normalizer(dataset, normalizer, cfg.normalization)
        arm_chunks = store.iter_validated_chunks(
            dataset.action_key, columns=slice(0, cls.arm_dim), episode_mask=dataset.train_mask,
        )
        normalizer.fit_field("action", arm_chunks)
        arm = normalizer["action"]
        # Hand joints stay in the coordinate system of the pretrained codebook.
        normalizer.fields["action"] = FieldNormalizer(
            torch.cat((arm.scale, hand_scale)),
            torch.cat((arm.offset, hand_offset)),
        )
        return model

    def __init__(
        self,
        *,
        num_codes: int,
        horizon: int,
        n_obs_steps: int,
        n_action_steps: int,
        action_dim: int,
        pc_dim: int,
        state_dim: int,
        num_points: int,
        pc_encoder_config: dict | None,
        fps_random_config: dict | None,
        rgb_backbone_config: dict | None,
        rgb_backbone_name: Literal["dino", "dinov3", "siglip"],
        n_layers: int,
        hidden_dim: int,
        n_head: int,
        mlp_ratio: float,
        qkv_bias: bool,
        qk_norm: bool,
        p_drop_attn: float,
        timestep_embed_dim: int,
        num_inference_steps: int,
        time_sample_mode: str,
        time_shift_alpha: float,
        action_repeat: int,
    ) -> None:
        if action_dim != self.arm_dim + self.hand_dim:
            raise ValueError("DQ-RISE requires 7 arm joints and 12 hand joints")

        obs_encoder = RGBPointObservationEncoder(
            pc_dim=pc_dim,
            state_dim=state_dim,
            num_points=num_points,
            n_obs_steps=n_obs_steps,
            pc_encoder_config=pc_encoder_config,
            fps_random_config=fps_random_config,
            rgb_backbone_config=rgb_backbone_config,
            rgb_backbone_name=rgb_backbone_name,
        )

        action_decoder = build_ditx_flow(
            horizon=horizon, action_dim=self.decoder_action_dim, n_obs_steps=n_obs_steps,
            obs_token_dim=obs_encoder.out_dim, hidden_dim=hidden_dim, n_layers=n_layers, n_head=n_head, mlp_ratio=mlp_ratio,
            p_drop_attn=p_drop_attn, timestep_embed_dim=timestep_embed_dim, qkv_bias=qkv_bias, qk_norm=qk_norm,
            factorized=False, num_inference_steps=num_inference_steps, action_repeat=action_repeat,
            time_sample_mode=time_sample_mode, time_shift_alpha=time_shift_alpha,
        )

        super().__init__(
            obs_encoder=obs_encoder,
            action_decoder=action_decoder,
            horizon=horizon,
            n_obs_steps=n_obs_steps,
            n_action_steps=n_action_steps,
            action_dim=action_dim,
        )
        self.hand_codebook = HandStateCodebook(self.hand_dim, num_codes)

    def _encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        normalized = self.normalizer["action"].normalize(actions)
        arm = normalized[..., : self.arm_dim]
        rank = self.hand_codebook.encode(normalized[..., self.arm_dim :])
        return torch.cat((arm, rank), dim=-1)

    def _decode_actions(self, prediction: torch.Tensor) -> torch.Tensor:
        arm = prediction[..., : self.arm_dim]
        hand = self.hand_codebook.decode(prediction[..., -1])
        return self.normalizer["action"].unnormalize(torch.cat((arm, hand), dim=-1))

    def extra_repr(self) -> str:
        return (
            f"action_dim={self.action_dim}, arm_dim={self.arm_dim}, "
            f"hand_dim={self.hand_dim}, "
            f"decoder_action_dim={self.decoder_action_dim}, "
            f"codes={self.hand_codebook.num_codes}"
        )
