"""Distill single-view VGGT trajectories into the R3DP temporal feature propagator."""

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.datasets.variants.r3dp import TFPDataset
from dexmani_policy.models.obs.rgb.r3dp import PATCH_START, TFPNet
from dexmani_policy.training.trainer import train_precision, train_steps


class TFPPretraining(nn.Module):
    """Supervise every recurrent prediction, using only the first frame to initialize history."""

    def __init__(self, image_size: list[int], mlp_ratio: float) -> None:
        super().__init__()
        self.tfpnet = TFPNet(image_size, mlp_ratio)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        teacher = batch["teacher"].float()
        prediction = self.tfpnet(batch["rgb"], teacher[:, 0])[:, :, :, PATCH_START:]
        # Eq. 10 sums over time and averages over samples, levels and spatial patches.
        distance = 1 - F.cosine_similarity(prediction.float(), teacher, dim=-1)
        return distance.sum(dim=1).mean(), {}


def train_tfpnet(cfg: dict[str, Any], *, checkpoint: dict[str, Any] | None = None) -> None:
    training = cfg["training"]
    if checkpoint is not None and checkpoint["global_step"] >= training["total_steps"]:
        print(f"Training already complete at step {checkpoint['global_step']}")
        return

    dataset = TFPDataset(cfg)
    dataset.bind_config(cfg, resume=checkpoint is not None)
    with train_precision(training):
        model = TFPPretraining(dataset.rgb_config["image_size"], **cfg["model"])
        if checkpoint is None:
            dataset.cache_episodes()
            model.tfpnet.load_dinov2(cfg["initialization"]["dinov2"])
        else:
            model.load_state_dict(checkpoint["model_state"], assign=True)

        device = torch.device(training["device"])
        model.to(device=device, dtype=torch.float32).train()
        trainable = (p for p in model.parameters() if p.requires_grad)
        optimizer = torch.optim.AdamW(trainable, **cfg["optimizer"], fused=device.type == "cuda")
        train_steps(cfg, dataset, model, optimizer, checkpoint=checkpoint)
