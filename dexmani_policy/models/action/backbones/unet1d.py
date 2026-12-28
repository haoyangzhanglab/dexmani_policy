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
        modulation = self.cond_encoder(activated_cond).unsqueeze(-1)

        if self.cond_predict_scale:
            # Diffusion Policy FiLM uses scale directly, without an identity offset.
            scale, bias = modulation.chunk(2, dim=1)
            out = torch.addcmul(bias, scale, out)
        else:
            out = out + modulation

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
        downsample_factor = 2 ** (len(down_dims) - 1)
        if horizon % downsample_factor:
            raise ValueError(f"UNet horizon must be divisible by {downsample_factor}, got {horizon}")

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

        # Initialize the bottleneck before the down and up paths to preserve seeded weights.
        mid_dim = down_dims[-1]
        self.mid_modules = nn.ModuleList(res_block(mid_dim, mid_dim) for _ in range(2))

        down_stages = nn.ModuleList()
        for level, (in_dim, out_dim) in enumerate(levels):
            first = res_block(in_dim, out_dim)
            second = res_block(out_dim, out_dim)
            downsample = (
                nn.Conv1d(out_dim, out_dim, kernel_size=3, stride=2, padding=1)
                if level < len(levels) - 1
                else nn.Identity()
            )
            down_stages.append(nn.ModuleList([first, second, downsample]))
        self.down_modules = down_stages

        # Skips enter before upsampling, so the full-resolution features have no matching stage.
        up_stages = nn.ModuleList()
        for out_dim, skip_dim in reversed(levels[1:]):
            first = res_block(2 * skip_dim, out_dim)
            second = res_block(out_dim, out_dim)
            upsample = nn.ConvTranspose1d(out_dim, out_dim, kernel_size=4, stride=2, padding=1)
            up_stages.append(nn.ModuleList([first, second, upsample]))
        self.up_modules = up_stages

        start_dim = down_dims[0]
        self.final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, kernel_size=kernel_size, n_groups=n_groups),
            nn.Conv1d(start_dim, input_dim, 1),
        )

    def forward(self, x: Tensor, timestep: Tensor, context: Tensor) -> Tensor:
        x = x.transpose(1, 2)
        num_paths = x.shape[0]
        t_embed = self.diffusion_step_encoder(timestep.expand(num_paths))
        if num_paths != context.shape[0]:
            # Match the observation-major order of repeat_actions.
            repeats = num_paths // context.shape[0]
            context = context.repeat_interleave(repeats, dim=0)
        activated_cond = F.mish(torch.cat([t_embed, context], dim=-1))

        skips = []
        for level, (first, second, downsample) in enumerate(self.down_modules):
            x = first(x, activated_cond)
            x = second(x, activated_cond)
            if level > 0:
                skips.append(x)
            x = downsample(x)

        for block in self.mid_modules:
            x = block(x, activated_cond)

        for first, second, upsample in self.up_modules:
            x = torch.cat((x, skips.pop()), dim=1)
            x = first(x, activated_cond)
            x = second(x, activated_cond)
            x = upsample(x)

        return self.final_conv(x).transpose(1, 2)
