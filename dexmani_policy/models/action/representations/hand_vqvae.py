"""Residual VQ-VAE for learning DQ-RISE hand poses (Section III-B)."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.models.action.representations.hand_codebook import codebook_distances
from dexmani_policy.models.layers import build_mlp


def init_orthogonal_weights(module: nn.Module) -> None:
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


class VectorQuantizerEMA(nn.Module):
    """Euclidean nearest-neighbor quantization with EMA codebook updates."""

    def __init__(self, dim: int, codebook_size: int, decay: float, threshold_ema_dead_code: float) -> None:
        super().__init__()
        self.decay = decay
        self.threshold_ema_dead_code = threshold_ema_dead_code

        # Preserve DQ-RISE's fan-in for its original (1, K, D) embedding.
        embed = nn.init.kaiming_uniform_(torch.empty(1, codebook_size, dim)).squeeze(0)
        self.register_buffer("embed", embed)
        self.register_buffer("embedding_sum", embed.clone())
        self.register_buffer("cluster_size", embed.new_ones(codebook_size))

    @torch.no_grad()
    def update_codebook(self, samples: Tensor, indices: Tensor) -> None:
        counts = torch.zeros_like(self.cluster_size).scatter_add_(0, indices, samples.new_ones(len(samples)))
        batch_sums = torch.zeros_like(self.embedding_sum).index_add_(0, indices, samples)
        self.cluster_size.lerp_(counts, 1 - self.decay)
        self.embedding_sum.lerp_(batch_sums, 1 - self.decay)

        # Laplace smoothing keeps the total count while protecting nearly empty clusters.
        total_count = self.cluster_size.sum()
        eps = 1e-5
        frequencies = (self.cluster_size + eps) / (total_count + len(self.cluster_size) * eps)
        smoothed_counts = frequencies * total_count
        self.embed.copy_(self.embedding_sum / smoothed_counts[:, None])

        threshold = self.threshold_ema_dead_code
        if not threshold:
            return

        expired = self.cluster_size < threshold
        num_expired = int(expired.sum())
        if num_expired:
            replacements = sample_vectors(samples, num_expired)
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
            # Use the prototype in the forward pass and the identity gradient for the encoder.
            quantized = x + (quantized - x).detach()
        return quantized, commitment


class ResidualVQ(nn.Module):
    """Residual quantization with learned, softmax-normalized layer weights."""

    def __init__(
        self, dim: int, num_quantizers: int, codebook_size: int, decay: float, threshold_ema_dead_code: float
    ) -> None:
        super().__init__()
        self.layer_weights = nn.Parameter(torch.full((num_quantizers,), 0.5))
        self.layers = nn.ModuleList(
            VectorQuantizerEMA(dim, codebook_size, decay=decay, threshold_ema_dead_code=threshold_ema_dead_code)
            for _ in range(num_quantizers)
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        residual = x
        output = torch.zeros_like(x)
        losses = []
        weights = self.layer_weights.softmax(0)

        for weight, layer in zip(weights, self.layers):
            quantized, loss = layer(residual)
            # Only reconstruction uses the learned weights. Each stage removes the full prototype.
            residual = residual - quantized.detach()
            output = output + weight * quantized
            losses.append(loss)

        return output, torch.stack(losses).sum()


class HandStateVQVAE(nn.Module):
    """Quantize the hand joint configuration at a single time step with a residual VQ-VAE."""

    def __init__(
        self,
        hand_dim: int,
        loss_weight: Sequence[float],
        latent_dim: int,
        hidden_dim: int,
        num_groups: int,
        codebook_size: int,
        num_layers: int,
        vq_decay: float,
        threshold_ema_dead_code: float,
    ) -> None:
        super().__init__()
        if len(loss_weight) != hand_dim:
            raise ValueError("loss_weight must contain one weight per hand joint")

        self.register_buffer("loss_weight", torch.tensor(loss_weight, dtype=torch.float32))
        self.quantizer = ResidualVQ(
            latent_dim,
            num_quantizers=num_groups,
            codebook_size=codebook_size,
            decay=vq_decay,
            threshold_ema_dead_code=threshold_ema_dead_code,
        )
        widths = [hand_dim] + [hidden_dim] * num_layers + [latent_dim]
        self.encoder = build_mlp(widths, activation=nn.ReLU, normalize=False).apply(init_orthogonal_weights)
        self.decoder = build_mlp(widths[::-1], activation=nn.ReLU, normalize=False).apply(init_orthogonal_weights)

    def forward(self, hand: Tensor) -> tuple[Tensor, Tensor]:
        latent = self.encoder(hand)
        quantized, commitment = self.quantizer(latent)
        recon = self.decoder(quantized)

        recon_loss = ((hand - recon).abs() * self.loss_weight).mean()
        return recon_loss, commitment
