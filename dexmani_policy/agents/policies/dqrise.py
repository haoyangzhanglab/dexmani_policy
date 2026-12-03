from __future__ import annotations

from typing import Literal

import torch

from dexmani_policy.agents.action_decoders.backbones.ditx import DiTX
from dexmani_policy.agents.action_decoders.flow import RectifiedFlow
from dexmani_policy.agents.hand_prior.codebook import HandStateCodebook
from dexmani_policy.agents.obs_encoder.rgb_point import RGBPointObservationEncoder
from dexmani_policy.agents.policies.base import Policy


class DQRISE(Policy):
    required_identity_fields = frozenset({"point_cloud", "camera_intrinsic", "camera_extrinsic"})
    supported_action_keys = ("action",)
    arm_dim = 7
    hand_dim = 12
    decoder_action_dim = arm_dim + 1

    @classmethod
    def build_for_training(cls, cfg, dataset, field_dims, *, checkpoint=None):
        from omegaconf import open_dict

        from dexmani_policy.agents.hand_prior.codebook import load_codebook
        from dexmani_policy.training.data import iter_validated_actions
        from dexmani_policy.training.initialization import (
            create_policy,
            initialize_policy,
        )

        source = cfg.initialization.codebook
        if checkpoint is not None:
            if source is not None:
                raise ValueError("Omit initialization.codebook when loading the fixed DQ-RISE table from initialization.policy")
            with open_dict(cfg.agent):
                cfg.agent.num_codes = checkpoint.effective_config["agent"]["num_codes"]
            for _ in iter_validated_actions(dataset):
                pass
            return super().build_for_training(cfg, dataset, field_dims, checkpoint=checkpoint)

        if source is None:
            raise ValueError("Fresh DQ-RISE training requires initialization.codebook")
        codebook, hand_affine = load_codebook(source, task_name=cfg.task_name, training_data=cfg.training_data)
        with open_dict(cfg.agent):
            cfg.agent.num_codes = codebook.num_codes
        model = create_policy(cfg, dataset)
        model.hand_codebook = codebook
        return initialize_policy(model, cfg, dataset, field_dims, hand_affine=hand_affine)

    def __init__(
        self,
        *,
        num_codes: int,
        hand_coordinate_dim: Literal[1] = 1,
        horizon: int = 16,
        n_obs_steps: int = 2,
        n_action_steps: int = 8,
        action_dim: int = 19,
        pc_dim: int = 3,
        state_dim: int = 19,
        num_points: int = 1024,
        pc_encoder_config: dict | None = None,
        fps_random_config: dict | None = None,
        rgb_backbone_config: dict | None = None,
        rgb_backbone_name: Literal["dino", "dinov3", "siglip"] = "dino",
        rgb_semantic_sampling: Literal["center", "group_mean"] = "center",
        n_layers: int = 8,
        hidden_dim: int = 256,
        n_head: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_norm: bool = True,
        p_drop_attn: float = 0.0,
        timestep_embed_dim: int = 128,
        num_inference_steps: int = 10,
        time_sample_mode: str = "beta",
        time_shift_alpha: float = 3.0,
        action_repeat: int = 4,
    ) -> None:
        if action_dim != self.arm_dim + self.hand_dim or hand_coordinate_dim != 1:
            raise ValueError("DQ-RISE requires 7 arm joints and 12 hand joints represented by one scalar hand rank")

        obs_encoder = RGBPointObservationEncoder(
            pc_dim=pc_dim,
            state_dim=state_dim,
            num_points=num_points,
            n_obs_steps=n_obs_steps,
            pc_encoder_config=pc_encoder_config,
            fps_random_config=fps_random_config,
            rgb_backbone_config=rgb_backbone_config,
            rgb_backbone_name=rgb_backbone_name,
            rgb_semantic_sampling=rgb_semantic_sampling,
        )

        backbone = DiTX(
            horizon=horizon,
            action_dim=self.decoder_action_dim,
            n_obs_steps=n_obs_steps,
            obs_token_dim=obs_encoder.out_dim,
            timestep_embed_dim=timestep_embed_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            n_head=n_head,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            p_drop_attn=p_drop_attn,
        )

        action_decoder = RectifiedFlow(
            model=backbone,
            num_inference_steps=num_inference_steps,
            action_repeat=action_repeat,
            share_context_kv=True,
            time_sample_mode=time_sample_mode,
            time_shift_alpha=time_shift_alpha,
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
