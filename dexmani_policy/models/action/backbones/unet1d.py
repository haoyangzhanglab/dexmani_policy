"""Temporal U-Net with global observation and time conditioning."""

from collections.abc import Sequence
from functools import partial
from itertools import pairwise

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.models.embeddings import TimestepEncoder


class Conv1dBlock(nn.Sequential):
    """Convolve along the trajectory before group normalization and Mish activation."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, n_groups: int) -> None:
        super().__init__(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_channels),
            nn.Mish(),
        )


class ConditionalResidualBlock1D(nn.Module):
    """Inject a global observation and time embedding into a temporal residual block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        kernel_size: int,
        n_groups: int,
        cond_predict_scale: bool,
    ) -> None:
        super().__init__()

        self.blocks = nn.ModuleList(
            Conv1dBlock(channels, out_channels, kernel_size, n_groups) for channels in (in_channels, out_channels)
        )

        self.cond_predict_scale = cond_predict_scale
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

        cond_channels = out_channels * 2 if cond_predict_scale else out_channels
        self.cond_encoder = nn.Linear(cond_dim, cond_channels)

    def forward(self, x: Tensor, activated_cond: Tensor) -> Tensor:
        out = self.blocks[0](x)
        embed = self.cond_encoder(activated_cond).unsqueeze(-1)

        if self.cond_predict_scale:
            # Diffusion Policy FiLM uses scale directly, without an identity offset.
            scale, bias = embed.chunk(2, dim=1)
            out = torch.addcmul(bias, scale, out)
        else:
            out = out + embed

        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    """Denoise [B, H, A] trajectories using a global history vector at every resolution."""

    def __init__(
        self,
        input_dim: int,
        context_dim: int,
        diffusion_step_embed_dim: int,
        down_dims: Sequence[int],
        kernel_size: int,
        n_groups: int,
        cond_predict_scale: bool,
        *,
        horizon: int,
    ) -> None:
        super().__init__()

        self.action_shape = (horizon, input_dim)
        divisor = 2 ** (len(down_dims) - 1)
        if horizon % divisor:
            raise ValueError(f"UNet horizon must be divisible by {divisor}, got {horizon}")

        self.diffusion_step_encoder = TimestepEncoder(
            pos_emb_dim=diffusion_step_embed_dim, output_dim=diffusion_step_embed_dim
        )

        res_block = partial(
            ConditionalResidualBlock1D,
            cond_dim=diffusion_step_embed_dim + context_dim,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale,
        )

        levels = list(pairwise([input_dim, *down_dims]))
        mid_dim = down_dims[-1]
        self.mid_modules = nn.ModuleList(res_block(mid_dim, mid_dim) for _ in range(2))

        self.down_modules = nn.ModuleList(
            nn.ModuleList(
                [
                    res_block(src, dst),
                    res_block(dst, dst),
                    nn.Conv1d(dst, dst, kernel_size=3, stride=2, padding=1) if i < len(levels) - 1 else nn.Identity(),
                ]
            )
            for i, (src, dst) in enumerate(levels)
        )

        self.up_modules = nn.ModuleList(
            nn.ModuleList(
                [
                    res_block(2 * dst, src),
                    res_block(src, src),
                    nn.ConvTranspose1d(src, src, kernel_size=4, stride=2, padding=1),
                ]
            )
            for src, dst in reversed(levels[1:])
        )

        start_dim = down_dims[0]
        self.final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, kernel_size=kernel_size, n_groups=n_groups),
            nn.Conv1d(start_dim, input_dim, 1),
        )

    def forward(self, x: Tensor, timestep: Tensor, context: Tensor) -> Tensor:
        x = x.transpose(1, 2)
        t_embed = self.diffusion_step_encoder(timestep.expand(x.shape[0]))
        if x.shape[0] != context.shape[0]:
            # Each repeated trajectory needs its own copy of the global condition.
            context = context.repeat_interleave(x.shape[0] // context.shape[0], dim=0)
        activated_cond = F.mish(torch.cat([t_embed, context], dim=-1))

        skips = []
        for index, (first_block, second_block, downsample) in enumerate(self.down_modules):
            x = first_block(x, activated_cond)
            x = second_block(x, activated_cond)
            if index > 0:
                skips.append(x)
            x = downsample(x)

        for mid_module in self.mid_modules:
            x = mid_module(x, activated_cond)

        for first_block, second_block, upsample in self.up_modules:
            x = torch.cat((x, skips.pop()), dim=1)
            x = first_block(x, activated_cond)
            x = second_block(x, activated_cond)
            x = upsample(x)

        return self.final_conv(x).transpose(1, 2)
