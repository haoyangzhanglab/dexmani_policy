"""Single-view R3DP visual fusion and joint conditioning."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.models.layers import merge_heads, split_projections
from dexmani_policy.models.obs.rgb.r3dp import GEOMETRY_DIM, IMAGE_MEAN, IMAGE_STD, PATCH_START, patch_grid
from dexmani_policy.models.obs.rgb.resnet import ResNetEncoder
from dexmani_policy.models.obs.rgb.vodp import PatchRoPE

VISUAL_DIM = 512
NUM_HEADS = 8


class SingleViewFusion(nn.Module):
    """MVFF with one RGB query per level and single-camera projective rotary attention."""

    def __init__(self, grid: tuple[int, int]) -> None:
        super().__init__()
        dim = VISUAL_DIM
        self.key = nn.Linear(GEOMETRY_DIM, dim)
        self.value = nn.Linear(GEOMETRY_DIM, dim)
        self.query = nn.Linear(dim, dim)
        self.cross_attn = nn.MultiheadAttention(dim, NUM_HEADS, batch_first=True)

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        rows, cols = grid
        xy = torch.cartesian_prod(torch.arange(rows), torch.arange(cols)).flip(1)
        self.rope = PatchRoPE(-xy, dim // NUM_HEADS // 2)
        self.inverse_rope = PatchRoPE(xy, dim // NUM_HEADS // 2)

        self.pool_query = nn.Parameter(torch.randn(1, 1, dim))
        self.pool_attn = nn.MultiheadAttention(dim, NUM_HEADS, batch_first=True)

    def rotate(self, x: Tensor, rope: PatchRoPE) -> Tensor:
        # Identical camera transforms cancel. Only the spatial half of each head rotates.
        camera, spatial = x.chunk(2, dim=-1)
        spatial = rope(spatial)
        return torch.cat((camera.expand_as(spatial), spatial), dim=-1).flatten(2, 3)

    def forward(self, visual: Tensor, geometry: Tensor) -> Tensor:
        batch, levels, patches, _ = geometry.shape
        query = self.query(visual)[:, None].expand(-1, levels, -1).reshape(batch * levels, 1, -1)
        tokens = geometry.flatten(0, 1)
        pooled, _ = self.cross_attn(query, self.key(tokens), self.value(tokens), need_weights=False)
        pooled = pooled.view(batch, levels, VISUAL_DIM)

        # Project the four level tokens before broadcasting them over the spatial grid.
        def project(projection: nn.Linear) -> Tensor:
            (heads,) = split_projections(projection(pooled), NUM_HEADS, count=1)
            return self.rotate(heads.unsqueeze(3), self.rope)

        attended = F.scaled_dot_product_attention(project(self.q_proj), project(self.k_proj), project(self.v_proj))
        attended = self.rotate(attended.unflatten(2, (levels, patches)), self.inverse_rope)
        fused = self.out_proj(merge_heads(attended))
        pooled, _ = self.pool_attn(self.pool_query.expand(batch, -1, -1), fused, fused, need_weights=False)
        return pooled[:, 0]


class R3DPObsEncoder(nn.Module):
    """Fuse a trainable RGB branch with propagated geometry and the normalized joint state."""

    def __init__(self, image_size: list[int], state_dim: int) -> None:
        super().__init__()
        self.resnet = ResNetEncoder(
            model_name="resnet18",
            tune_mode="full",
            norm_mode="group_norm",
            readout="avg",
            out_dim=VISUAL_DIM,
            num_keypoints=32,
            image_mean=IMAGE_MEAN,
            image_std=IMAGE_STD,
        )
        self.fusion = SingleViewFusion(patch_grid(image_size))
        self.out_dim = VISUAL_DIM + state_dim

    def forward(self, rgb: Tensor, geometry: Tensor, state: Tensor) -> Tensor:
        visual = self.fusion(self.resnet(rgb), geometry[:, :, PATCH_START:])
        return torch.cat((visual, state), dim=-1)
