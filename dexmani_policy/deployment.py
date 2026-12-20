"""仿真与真机共用的策略恢复、观测准备及物理动作输出。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from dexmani_policy.common.actions import validate_action_steps
from dexmani_policy.common.io import load_checkpoint
from dexmani_policy.common.observations import (
    POINT_CLOUD_FIELDS,
    frame_dtype,
    observation_tensors,
    validate_frame_array,
    validate_frames,
)
from dexmani_policy.models.build import build_policy

__all__ = ["PolicyInfo", "PolicyRuntime", "load_policy"]


@dataclass(frozen=True)
class PolicyInfo:
    checkpoint_path: str
    weights: str
    inference_steps: int
    task_name: str
    observation_fields: tuple[str, ...]
    n_obs_steps: int
    n_action_steps: int
    future_steps: int
    control_action_dim: int
    action_mode: str
    supports_rtc: bool
    control_dt_s: float
    data_processing: dict | None
    sampler: str | None = None
    timestep_spacing: str | None = None
    inference_init: str | None = None
    noise_shape: tuple[int, int] | None = None
    compile_mode: str | None = None


@torch.inference_mode(False)  # RTC needs ordinary weights even when the caller is in inference mode.
def load_policy(
    path, *, weights=None, inference_steps=None, sampler=None, timestep_spacing=None, inference_init=None,
    action_steps=None, device="cuda:0", seed=0, compile_mode=None,
):
    """Restore the policy and its effective settings for inference or evaluation."""
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = (path / "checkpoints/latest.pt").resolve()
    checkpoint = load_checkpoint(path)
    cfg = checkpoint["effective_config"]
    step = checkpoint["global_step"]
    if weights is None:
        weights = "ema" if cfg["training"]["use_ema"] else "raw"
    state_key = {"ema": "ema_model_state", "raw": "model_state"}[weights]
    state = checkpoint[state_key]
    if state is None:
        raise ValueError("Requested EMA weights are absent; select raw explicitly")
    del checkpoint

    # Keep the checkpoint's training recipe intact when overriding the sampling protocol.
    decoder = cfg["policy"]["decoder"].copy()
    for key, value in (
        ("num_inference_steps", inference_steps), ("sampler", sampler),
        ("timestep_spacing", timestep_spacing), ("inference_init", inference_init),
    ):
        if value is not None:
            if key not in decoder:
                raise ValueError(f"{cfg['policy_name']} does not support overriding {key}")
            decoder[key] = value

    inference_cfg = dict(cfg, policy=dict(cfg["policy"], decoder=decoder))
    with torch.random.fork_rng(devices=[]):
        model = build_policy(inference_cfg, state_dict=state)
    model.to(device=device, dtype=torch.float32).eval()
    if "rgb" in cfg["policy"]["encoder"] and model.obs_encoder.rgb_encoder.tune_mode == "lora":
        rgb_encoder = model.obs_encoder.rgb_encoder
        rgb_encoder.backbone = rgb_encoder.backbone.merge_and_unload(safe_merge=True)
    # RTC only differentiates the noisy action, never the deployed weights.
    model.requires_grad_(False)
    if compile_mode is not None:
        model.compile_backbone(mode=compile_mode)
    if action_steps is None:
        action_steps = cfg["n_action_steps"]
    info = PolicyInfo(
        checkpoint_path=str(path),
        weights=weights,
        inference_steps=decoder["num_inference_steps"],
        sampler=decoder.get("sampler"),
        timestep_spacing=decoder.get("timestep_spacing"),
        inference_init=decoder.get("inference_init"),
        compile_mode=model.compile_mode,
        noise_shape=model.noise_shape,
        task_name=cfg["task_name"],
        observation_fields=tuple(cfg["dataset"]["sensor_modalities"]),
        n_obs_steps=cfg["n_obs_steps"],
        n_action_steps=validate_action_steps(action_steps, model.future_steps),
        future_steps=model.future_steps,
        control_action_dim=cfg["shape_meta"]["action"][-1],
        action_mode={"action": "joint", "action_ee": "eef", "action_rotvec": "eef_rotvec"}[cfg["action_key"]],
        supports_rtc=model.supports_rtc,
        control_dt_s=cfg["control_dt_s"],
        data_processing=cfg["data_processing"],
    )
    return PolicyRuntime(model, info, config=cfg, global_step=step, seed=seed)


class PolicyRuntime:
    def __init__(self, model, info, *, config, global_step, seed):
        self.model = model
        self.info = info
        self.config = config
        self.global_step = global_step
        self.policy_name = config["policy_name"]
        self.action_key = config["action_key"]
        self.training_action_steps = config["n_action_steps"]
        self.observation_shapes = {key: tuple(config["shape_meta"][key]) for key in info.observation_fields}
        self.calibrated_rgb_hw = (
            self.observation_shapes["rgb"][:2] if "camera_intrinsic" in self.observation_shapes else None
        )
        self.generator = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)

    def check_point_count(self, available):
        patch = self.config["policy"]["encoder"].get("patch")
        if patch is not None:
            required = max(patch["num_patches"], patch["group_size"])
            if min(available, patch["num_points"]) < required:
                raise ValueError(f"point_cloud: encoder requires at least {required} points")

    def evaluation_dataset(self, path):
        """Read unaugmented windows with training-time alignment, regardless of execution overrides."""
        from dexmani_policy.datasets.demonstrations import DemonstrationDataset

        info = self.info
        dataset = DemonstrationDataset(
            path, sensor_modalities=list(info.observation_fields), action_key=self.action_key,
            pc_dim=self.config["policy"]["encoder"].get("pc_dim"),
            point_cloud_key=self.config["dataset"].get("point_cloud_key", "point_cloud"),
            horizon=self.config["horizon"], n_obs_steps=info.n_obs_steps,
            n_action_steps=self.training_action_steps, mask_action_padding=self.model.mask_action_padding,
            stream_fields=(*info.observation_fields, self.action_key),
            seed=0, val_episodes=0, max_train_episodes=None,
        )
        dataset.episode_store.validate_task(info.task_name)
        return dataset

    def reset_episode(self, *, seed=None):
        self.generator.manual_seed(self.generator.initial_seed() if seed is None else seed)

    def prepare_observations(self, observation):
        n_obs_steps = self.info.n_obs_steps
        batch = {}
        for name, shape in self.observation_shapes.items():
            width = shape[-1]
            value = np.asarray(observation[name])
            validate_frame_array(name, value, width=width)
            if len(value) < n_obs_steps:
                raise ValueError(f"Policy history {name} requires at least {n_obs_steps} frames")
            value = value[-n_obs_steps:]
            if name in POINT_CLOUD_FIELDS:
                value = value[..., :width]
            value = np.ascontiguousarray(value, dtype=frame_dtype(name))
            validate_frames(name, value)
            batch[name] = value[None]
        tensors = observation_tensors(batch, self.config["policy"]["encoder"].get("rgb"))
        return {name: tensor.to(self.generator.device, non_blocking=True) for name, tensor in tensors.items()}

    def predict_batch(
        self, observations: dict[str, torch.Tensor], *, generator: torch.Generator | None = None,
        output_device: str | torch.device | None = None, **kwargs,
    ) -> torch.Tensor:
        """Predict independent observation windows. Use output_device="cpu" for control actions."""
        for name, shape in self.observation_shapes.items():
            if name in POINT_CLOUD_FIELDS and observations[name].shape[-1] > shape[-1]:
                observations = {**observations, name: observations[name][..., :shape[-1]]}
        if self.calibrated_rgb_hw is not None:
            # Transfer both matrices together so an external CUDA batch synchronizes only once.
            camera = torch.cat((observations["camera_intrinsic"], observations["camera_extrinsic"]), dim=-1)
            matrices = camera.detach().to(device="cpu", dtype=torch.float32).numpy()
            validate_frames("camera_intrinsic", matrices[..., :9])
            validate_frames("camera_extrinsic", matrices[..., 9:])
        return self.predict_prepared(observations, generator=generator, output_device=output_device, **kwargs)

    def predict_prepared(self, observations, *, generator=None, output_device=None, **kwargs) -> torch.Tensor:
        """Run already validated windows without reading camera tensors back from the device."""
        if self.calibrated_rgb_hw is not None:
            hw = observations["rgb"].shape[-2:]
            if hw != self.calibrated_rgb_hw:
                raise ValueError(f"Expected RGB at {self.calibrated_rgb_hw} with matching camera_intrinsic, got {hw}")
        if generator is None:
            generator = self.generator
        with torch.inference_mode(), torch.autocast(device_type=self.generator.device.type, enabled=False):
            prediction = self.model.predict_action(observations, generator=generator, **kwargs)
        batch_size = len(next(iter(observations.values())))
        expected = (batch_size, self.info.future_steps, self.info.control_action_dim)
        if prediction.shape != expected:
            raise ValueError(f"Physical policy prediction requires shape {expected}, got {tuple(prediction.shape)}")
        # Check physical actions at the control boundary.
        prediction = prediction.to(device=output_device, dtype=torch.float32)
        if prediction.device.type == "cpu" and not torch.isfinite(prediction).all():
            raise ValueError("Nonfinite physical policy prediction")
        return prediction

    def predict(self, observation, *, noise=None, rtc_prefix=None, delay_steps=0, rtc_guidance_cap=0.0):
        """返回完整物理动作窗口。可传入形状为 info.noise_shape 的初值做配对实验。"""
        if noise is not None:
            noise = torch.as_tensor(noise).unsqueeze(0)
        if rtc_prefix is not None:
            rtc_prefix = torch.from_numpy(np.ascontiguousarray(rtc_prefix)).unsqueeze(0)
        prediction = self.predict_prepared(
            self.prepare_observations(observation), noise=noise, rtc_prefix=rtc_prefix,
            delay_steps=delay_steps, rtc_guidance_cap=rtc_guidance_cap, output_device="cpu",
        )
        return prediction[0].contiguous().numpy()

    def warmup(self, observation, *, rtc_delay=0, rtc_guidance_cap=None):
        observations = self.prepare_observations(observation)
        generator_state = self.generator.get_state()
        try:
            prefix = self.predict_prepared(observations, output_device="cpu")
            if rtc_guidance_cap is not None:
                self.predict_prepared(
                    observations, rtc_prefix=prefix, delay_steps=rtc_delay,
                    rtc_guidance_cap=rtc_guidance_cap, output_device="cpu",
                )
        finally:
            self.generator.set_state(generator_state)
