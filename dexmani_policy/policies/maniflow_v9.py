"""ManiFlow V4 with a learned combination of local mean and max features."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from dexmani_policy.models.obs.pointcloud.transformer import ContextPointPatchTokenizer
from dexmani_policy.policies.maniflow_patch import ConcatPointPatchObsEncoder, ManiFlowPatchPolicy


class MeanMaxProjection(nn.Linear):
    """Start at [0, I] without consuming any of V4's seeded random draws."""

    def __init__(self, channels: int) -> None:
        super().__init__(2 * channels, channels)

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.weight[:, :self.out_features])
        nn.init.eye_(self.weight[:, self.out_features:])
        nn.init.zeros_(self.bias)


class MeanMaxPointPatchTokenizer(ContextPointPatchTokenizer):
    """Keep V4's full-patch max context and reduce the second MLP in neighbor chunks."""

    def __init__(self, input_channels: int, *, hidden_dim: int, **patch) -> None:
        super().__init__(input_channels, hidden_dim=hidden_dim, **patch)
        self.pool_projection = MeanMaxProjection(hidden_dim)

    def chunk_statistics(
        self, features: torch.Tensor, context: torch.Tensor, invalid: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        conditioned = torch.cat((features, context.expand_as(features)), dim=-1)
        h = self.context_mlp(conditioned)
        # Retain only a sum and a maximum per chunk, including during checkpointing.
        dtype = torch.float32 if h.dtype in (torch.float16, torch.bfloat16) else h.dtype
        if invalid is None:
            return h.sum(dim=-2, dtype=dtype), h.max(dim=-2).values
        total = h.masked_fill(invalid, 0).sum(dim=-2, dtype=dtype)
        return total, h.masked_fill(invalid, -torch.inf).max(dim=-2).values

    def pool_patches(self, point_features: torch.Tensor, neighbor_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Pool [..., K, C] features. V4's dense kNN supplies K valid neighbors."""
        count = point_features.shape[-2]
        invalid = None
        if neighbor_mask is not None:
            if neighbor_mask.dtype != torch.bool or neighbor_mask.shape != point_features.shape[:-1]:
                raise ValueError("neighbor_mask must be boolean with shape [..., K] matching the point features")
            invalid = ~neighbor_mask.unsqueeze(-1)
            count = neighbor_mask.sum(dim=-1, keepdim=True)
            if (count == 0).any():
                raise ValueError("Every patch requires at least one valid neighbor")
            point_features = point_features.masked_fill(invalid, -torch.inf)
        context = point_features.amax(dim=-2, keepdim=True)
        if invalid is not None:
            point_features = point_features.masked_fill(invalid, 0)

        recompute = self.checkpoint_context_mlp and self.training and torch.is_grad_enabled()
        total = maximum = None
        for start in range(0, point_features.shape[-2], self.point_chunk_size):
            span = slice(start, start + self.point_chunk_size)
            chunk = point_features[..., span, :]
            mask = None if invalid is None else invalid[..., span, :]
            if recompute:
                subtotal, peak = checkpoint(
                    self.chunk_statistics, chunk, context, mask, use_reentrant=False, preserve_rng_state=False,
                )
            else:
                subtotal, peak = self.chunk_statistics(chunk, context, mask)
            total = subtotal if total is None else total + subtotal
            # Preserve V4's first-winner gradient even for ties across chunk boundaries.
            maximum = peak if maximum is None else torch.where(peak > maximum, peak, maximum)

        mean = (total / count).to(maximum.dtype)
        return self.pool_projection(torch.cat((mean, maximum), dim=-1))


class ManiFlowV9ObsEncoder(ConcatPointPatchObsEncoder):
    def __init__(self, pc_dim: int, final_pooling: str, **encoder) -> None:
        if pc_dim != 3:
            raise ValueError("ManiFlow V9 requires XYZ (pc_dim=3)")
        tokenizers = {"mean_max": MeanMaxPointPatchTokenizer, "max": ContextPointPatchTokenizer}
        super().__init__(pc_dim=pc_dim, patch_encoder_class=tokenizers[final_pooling], **encoder)


class ManiFlowV9Policy(ManiFlowPatchPolicy):
    concat_encoder_class = ManiFlowV9ObsEncoder
