import torch
from torch import nn

from dexmani_policy.agents.action_decoders.backbones.hantoken import HanTokenBackbone
from dexmani_policy.agents.obs_encoder.proprio import StateEncoder
from dexmani_policy.agents.obs_encoder.rgb_point import RGBPointObservationEncoder
from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.common.pytorch_util import quaternion_to_rotvec


class ArmHandStateEncoder(nn.Module):
    def __init__(self, state_dim: int, out_dim: int) -> None:
        super().__init__()
        self.arm = StateEncoder(7, out_dim)
        self.hand = StateEncoder(state_dim - 7, out_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.arm(state[..., :7]) + self.hand(state[..., 7:])


class HanTokenObservationEncoder(RGBPointObservationEncoder):
    state_encoder_cls = ArmHandStateEncoder

    def __init__(self, n_obs_steps: int, hidden_dim: int, **encoder) -> None:
        super().__init__(n_obs_steps=n_obs_steps, **encoder)
        self.projection = nn.Linear(self.out_dim, hidden_dim)
        self.out_dim = hidden_dim
        self.frame_embedding = nn.Parameter(torch.zeros(n_obs_steps, 1, hidden_dim))

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = self.projection(super().forward(obs))
        frames = tokens.unflatten(1, (self.n_obs_steps, -1))
        return (frames + self.frame_embedding.to(tokens.dtype)).flatten(1, 2)


class HanToken(Policy):
    required_identity_fields = frozenset({"point_cloud", "camera_intrinsic", "camera_extrinsic"})
    supported_action_keys = ("action_rotvec",)

    def __init__(
        self, horizon: int, n_obs_steps: int, n_action_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        if action_dim != 22 or encoder["state_key"] != "proprio" or encoder["state_dim"] != 23:
            raise ValueError("HanToken requires single-arm DexJoCo action_rotvec (22) and proprio (23)")
        if decoder["num_inference_steps"] != 1:
            raise ValueError("HanToken requires num_inference_steps=1")
        obs_encoder = HanTokenObservationEncoder(n_obs_steps, backbone["hidden_dim"], **encoder)
        action_decoder = HanTokenBackbone(horizon - (n_obs_steps - 1), **backbone)
        super().__init__(
            obs_encoder, action_decoder, horizon, n_obs_steps, n_action_steps, action_dim, center_rotvec=center_rotvec,
        )

    def preprocess_obs(self, obs_dict: dict) -> dict:
        frames = super().preprocess_obs(obs_dict)
        raw_hand = obs_dict["proprio"][..., 7:].flatten(0, 1)
        hand = self.normalizer["action"].normalize(raw_hand, channels=slice(6, None))
        frames["proprio"] = torch.cat((frames["proprio"][:, :7], hand), dim=-1)
        return frames

    def predict_normalized(self, obs_dict: dict) -> torch.Tensor:
        proprio = obs_dict["proprio"][:, -1]
        rotvec = quaternion_to_rotvec(proprio[:, 3:7])
        current = self.encode_actions(torch.cat((proprio[:, :3], rotvec, proprio[:, 7:]), dim=-1))
        return self.action_decoder(self.encode_obs(obs_dict), current)

    def loss_weight(self, batch: dict) -> int:
        return int(batch["action_valid"][:, self.action_start_index:].sum())

    def forward(
        self, batch: dict, *, log_metrics: bool = True, ema_agent: Policy | None = None,
    ) -> tuple[torch.Tensor, dict]:
        prediction = self.predict_normalized(batch["obs"])
        target = self.encode_actions(batch["action"][:, self.action_start_index:])
        valid = batch["action_valid"][:, self.action_start_index:]
        error = (prediction.float() - target.float()).abs()
        count = valid.sum()

        def masked_mean(values):
            return (values.mean(dim=-1) * valid).sum() / count

        loss = masked_mean(error)
        metrics = {}
        if log_metrics:
            metrics = {
                "loss": loss.detach(), "loss_arm": masked_mean(error[..., :6].detach()),
                "loss_hand": masked_mean(error[..., 6:].detach()),
            }
        return loss, metrics

    @torch.no_grad()
    def predict_action(
        self, obs_dict: dict, inference_steps: int | None = None, *, generator: torch.Generator | None = None,
        rtc_prefix: torch.Tensor | None = None, delay_steps: int = 0, rtc_guidance_cap: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        if inference_steps not in (None, 1):
            raise ValueError("HanToken requires one inference step")
        if rtc_prefix is not None or delay_steps or rtc_guidance_cap:
            raise NotImplementedError("HanToken does not support RTC")
        return {"future_actions": self.decode_actions(self.predict_normalized(obs_dict))}

    def compile_backbone(self, **compile_kwargs) -> None:
        self.action_decoder.compile(**compile_kwargs)
