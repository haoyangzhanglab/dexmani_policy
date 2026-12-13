"""Single-step hand-state quantization adapted from RISE-Policy/DQ-RISE."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.agents.action_repr.codebook import codebook_distances
from dexmani_policy.agents.modules import build_mlp
from dexmani_policy.common.config import positive_int


def orthogonal_init(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight)
        nn.init.zeros_(module.bias)


def sample_vectors(samples: Tensor, count: int) -> Tensor:
    size = len(samples)
    if size >= count:
        indices = torch.randperm(size, device=samples.device)[:count]
    else:
        indices = torch.randint(size, (count,), device=samples.device)
    return samples[indices]


class EMAVectorQuantizer(nn.Module):
    """Euclidean nearest-neighbor quantization with EMA codebook updates."""

    def __init__(
        self,
        dim: int,
        codebook_size: int,
        decay: float = 0.8,
        eps: float = 1e-5,
        threshold_ema_dead_code: float = 0,
    ) -> None:
        super().__init__()
        self.codebook_size = codebook_size
        self.decay = decay
        self.eps = eps
        self.threshold_ema_dead_code = threshold_ema_dead_code

        # Preserve DQ-RISE's fan-in for its original (1, K, D) embedding.
        embed = nn.init.kaiming_uniform_(torch.empty(1, codebook_size, dim)).squeeze(0)
        self.register_buffer("embed", embed)
        self.register_buffer("embedding_sum", embed.clone())
        self.register_buffer("cluster_size", embed.new_ones(codebook_size))
        self.register_buffer("epoch_hits", torch.zeros(codebook_size, dtype=torch.long), persistent=False)

    @torch.no_grad()
    def update_codebook(self, samples: Tensor, indices: Tensor) -> None:
        counts = torch.zeros_like(self.cluster_size).scatter_add_(0, indices, samples.new_ones(len(samples)))
        sums = torch.zeros_like(self.embedding_sum).index_add_(0, indices, samples)
        self.epoch_hits.add_(counts.long())
        self.cluster_size.lerp_(counts, 1 - self.decay)
        self.embedding_sum.lerp_(sums, 1 - self.decay)
        total = self.cluster_size.sum()
        smoothed = (self.cluster_size + self.eps) / (total + self.codebook_size * self.eps) * total
        self.embed.copy_(self.embedding_sum / smoothed[:, None])

        threshold = self.threshold_ema_dead_code
        if not threshold:
            return
        expired = self.cluster_size < threshold
        count = int(expired.sum())
        if count:
            replacements = sample_vectors(samples, count)
            self.embed[expired] = replacements
            self.cluster_size[expired] = threshold
            self.embedding_sum[expired] = replacements * threshold

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        samples = x.detach().reshape(-1, x.shape[-1]).to(self.embed.dtype)
        indices = codebook_distances(samples, self.embed).argmin(-1)
        quantized = F.embedding(indices, self.embed).reshape_as(x)
        commitment = F.mse_loss(quantized.detach().float(), x.float())
        if self.training:
            self.update_codebook(samples, indices)
            quantized = x + (quantized - x).detach()
        return quantized, commitment


class ResidualVectorQuantizer(nn.Module):
    """Residual quantization with learned, softmax-normalized layer weights."""

    def __init__(self, dim: int, num_quantizers: int, codebook_size: int, **kwargs) -> None:
        super().__init__()
        positive_int(num_quantizers, "num_quantizers")
        positive_int(codebook_size, "codebook_size")
        self.layer_weights = nn.Parameter(torch.full((num_quantizers,), 0.5))
        self.layers = nn.ModuleList(
            [EMAVectorQuantizer(dim, codebook_size, **kwargs) for _ in range(num_quantizers)]
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        residual = x
        output = torch.zeros_like(x)
        losses = []
        weights = self.layer_weights.softmax(0)
        for weight, layer in zip(weights, self.layers):
            quantized, loss = layer(residual)
            residual = residual - quantized.detach()
            output = output + weight * quantized
            losses.append(loss)
        return output, torch.stack(losses).sum()

    @torch.no_grad()
    def pop_epoch_metrics(self) -> dict[str, dict[str, int | float]]:
        summaries = []
        for layer in self.layers:
            hits = layer.epoch_hits
            p = hits.float() / hits.sum().clamp_min(1)
            perplexity = (-torch.special.xlogy(p, p).sum()).exp()
            max_norm = layer.embed.double().norm(dim=-1).max()
            valid = layer.embedding_sum.isfinite().all() & layer.cluster_size.isfinite().all()
            summaries.append(torch.stack((hits.count_nonzero(), perplexity, max_norm, valid)))

        # Transfer all layer diagnostics together to synchronize only once per epoch.
        metrics = {}
        for i, (used, perplexity, max_norm, valid) in enumerate(torch.stack(summaries).tolist()):
            if not valid or not math.isfinite(max_norm) or not math.isfinite(perplexity):
                raise FloatingPointError(f"Non-finite VQ state or perplexity in layer {i}")
            if not used:
                raise FloatingPointError(f"No assignments in VQ layer {i}")
            metrics[f"vq_layer_{i}"] = {
                "used_codes": int(used), "perplexity": perplexity,
                "zero_hit_ratio": 1 - used / self.layers[i].codebook_size,
                "max_embedding_norm": max_norm,
            }

        for layer in self.layers:
            layer.epoch_hits.zero_()
        return metrics


class HandVQVAE(nn.Module):
    """Residual VQ-VAE for individual hand states, independent of action chunks."""

    def __init__(
        self,
        hand_dim: int,
        loss_weight: Sequence[float],
        latent_dim: int = 256,
        hidden_dim: int = 512,
        num_groups: int = 2,
        codebook_size: int = 4,
        num_layers: int = 6,
        vq_decay: float = 0.8,
        threshold_ema_dead_code: float = 0,
    ) -> None:
        super().__init__()
        if len(loss_weight) != hand_dim:
            raise ValueError("loss_weight must contain one weight per hand joint")
        positive_int(num_layers, "num_layers")

        self.register_buffer("loss_weight", torch.tensor(loss_weight, dtype=torch.float32))
        self.quantizer = ResidualVectorQuantizer(
            latent_dim,
            num_groups,
            codebook_size,
            decay=vq_decay,
            threshold_ema_dead_code=threshold_ema_dead_code,
        )
        widths = [hand_dim] + [hidden_dim] * num_layers + [latent_dim]
        self.encoder = build_mlp(widths, activation=nn.ReLU, normalize=False).apply(orthogonal_init)
        self.decoder = build_mlp(widths[::-1], activation=nn.ReLU, normalize=False).apply(orthogonal_init)

    def forward(self, hand: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        quantized, commitment = self.quantizer(self.encoder(hand))
        reconstruction = self.decoder(quantized)
        reconstruction_loss = ((hand - reconstruction).abs() * self.loss_weight).mean()
        with torch.no_grad():
            mse = F.mse_loss(hand, reconstruction)
        return reconstruction_loss, commitment, mse

    @property
    def codebooks(self) -> Tensor:
        return torch.stack([layer.embed for layer in self.quantizer.layers])
