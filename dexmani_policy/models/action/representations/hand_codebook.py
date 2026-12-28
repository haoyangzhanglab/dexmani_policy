"""DQ-RISE hand state quantization and continuous relaxation (Sections III-B and III-C)."""

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.common.normalizer import FieldNormalizer
from dexmani_policy.models.layers import build_mlp


def codebook_distances(values: Tensor, prototypes: Tensor) -> Tensor:
    """Direct FP32 distances preserve nearest indices for nearly coincident poses."""
    with torch.autocast(device_type=values.device.type, enabled=False):
        return torch.cdist(values.float(), prototypes.float(), compute_mode="donot_use_mm_for_euclid_dist")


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
        embedding_sums = torch.zeros_like(self.embedding_sum).index_add_(0, indices, samples)
        self.cluster_size.lerp_(counts, 1 - self.decay)
        self.embedding_sum.lerp_(embedding_sums, 1 - self.decay)

        total_count = self.cluster_size.sum()
        eps = 1e-5
        smoothed_counts = (self.cluster_size + eps) / (total_count + len(self.cluster_size) * eps) * total_count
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
            VectorQuantizerEMA(dim, codebook_size, decay, threshold_ema_dead_code) for _ in range(num_quantizers)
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
            latent_dim, num_groups, codebook_size, decay=vq_decay, threshold_ema_dead_code=threshold_ema_dead_code
        )
        widths = [hand_dim] + [hidden_dim] * num_layers + [latent_dim]
        self.encoder = build_mlp(widths, activation=nn.ReLU, normalize=False).apply(init_orthogonal_weights)
        self.decoder = build_mlp(widths[::-1], activation=nn.ReLU, normalize=False).apply(init_orthogonal_weights)

    def forward(self, hand: Tensor) -> tuple[Tensor, Tensor]:
        quantized, commitment = self.quantizer(self.encoder(hand))
        recon = self.decoder(quantized)
        recon_loss = ((hand - recon).abs() * self.loss_weight).mean()
        return recon_loss, commitment


@torch.no_grad()
def reindex_hand_states(
    model: HandStateVQVAE, hand_bounds: Tensor, normalizer: FieldNormalizer, *, use_learned_weights: bool
) -> Tensor:
    """Decode all RVQ combinations and order the hand states by PC1 of the joint angles in radians."""
    embeddings = torch.stack([layer.embed for layer in model.quantizer.layers]).cpu()
    num_groups, codebook_size, _ = embeddings.shape
    codes = torch.arange(codebook_size)
    indices = torch.cartesian_prod(*([codes] * num_groups)).reshape(-1, num_groups)
    combinations = embeddings[torch.arange(num_groups), indices]

    if use_learned_weights:
        weights = model.quantizer.layer_weights.cpu().softmax(0)
        latents = (combinations * weights[:, None]).sum(dim=1)
    else:
        latents = combinations.mean(dim=1)

    # Score snapshots with the same CPU decoder arithmetic used by export.
    decoder_state = {name: tensor.cpu() for name, tensor in model.decoder.state_dict().items()}
    poses = torch.func.functional_call(model.decoder, decoder_state, (latents,)).float()
    if not torch.isfinite(poses).all():
        raise ValueError("VQ decoder produced non-finite hand states")
    poses.clamp_(min=hand_bounds[0], max=hand_bounds[1])

    # The learned table stores float32 radians. The equal-weight table stores normalized poses.
    angles = normalizer.unnormalize(poses if use_learned_weights else poses.double())
    centered = angles.double().numpy()
    centered = centered - centered.mean(axis=0)
    principal_axis = np.linalg.svd(centered, full_matrices=False)[2][0]

    # Fix the arbitrary sign of PC1 so the same pose keeps its rank across exports.
    if principal_axis[np.abs(principal_axis).argmax()] < 0:
        principal_axis = -principal_axis
    pose_order = np.argsort(centered @ principal_axis, kind="stable")
    return (angles if use_learned_weights else poses)[pose_order]


class HandStateCodebook(nn.Module):
    """Map hand states to continuous ranks in [-1, 1] and back to the nearest ordered prototype."""

    def __init__(self, hand_dim: int, num_codes: int) -> None:
        super().__init__()
        self.register_buffer("hand_prototypes", torch.empty(num_codes, hand_dim, dtype=torch.float32))

    @torch.no_grad()
    def encode(self, hand: Tensor) -> Tensor:
        """Choose the nearest full hand pose, then encode its ordered rank."""
        num_codes, hand_dim = self.hand_prototypes.shape
        distances = codebook_distances(hand.reshape(-1, hand_dim), self.hand_prototypes)
        nearest, indices = distances.min(-1)
        continuous = indices.float() / max(num_codes - 1, 1) * 2.0 - 1.0
        # Keep invalid poses visible to the trainer's finite-loss check.
        return continuous.masked_fill_(~nearest.isfinite(), torch.nan).reshape(*hand.shape[:-1], 1)

    def decode(self, continuous: Tensor) -> Tensor:
        """Round scalar ranks half-up and return their hand poses."""
        # Gather only valid indices and propagate invalid ranks to the control output check.
        invalid = ~torch.isfinite(continuous)
        scaled = (continuous.float().clamp(-1.0, 1.0) + 1.0) * 0.5 * (len(self.hand_prototypes) - 1)
        indices = torch.floor(scaled + 0.5).masked_fill_(invalid, 0).long()
        return self.hand_prototypes[indices].masked_fill(invalid.unsqueeze(-1), torch.nan)
