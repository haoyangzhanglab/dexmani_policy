"""GAP joint action and future geometry decoder."""

import torch
from torch import Tensor, nn

from dexmani_policy.models.embeddings import SinusoidalPosEmb


class GAPTransformer(nn.Module):
    """Denoise actions alongside learned Pi3 queries, with positions on Q/K only."""

    def __init__(
        self,
        horizon: int,
        action_dim: int,
        feature_dim: int,
        pi3_grid: tuple[int, int],
        decoder_depth: int,
        decoder_heads: int,
        decoder_dim_feedforward: int,
        decoder_dropout: float,
        timestep_embed_dim: int,
    ) -> None:
        super().__init__()
        self.action_shape = (horizon, action_dim)
        self.action_pos_embed = nn.Embedding(horizon, feature_dim)
        self.action_embed = nn.Sequential(
            nn.Linear(action_dim, feature_dim), nn.SiLU(), nn.Linear(feature_dim, feature_dim)
        )

        self.time_encoding = SinusoidalPosEmb(timestep_embed_dim)
        self.timestep_embed = nn.Sequential(
            nn.Linear(timestep_embed_dim, feature_dim), nn.SiLU(), nn.Linear(feature_dim, feature_dim)
        )
        self.timestep_pos_embed = nn.Embedding(1, feature_dim)

        layer = nn.TransformerDecoderLayer(
            d_model=feature_dim,
            nhead=decoder_heads,
            dim_feedforward=decoder_dim_feedforward,
            dropout=decoder_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(layer, decoder_depth)

        self.action_head = nn.Linear(feature_dim, action_dim)
        self.pi3_query_embed = nn.Parameter(torch.randn(*pi3_grid, feature_dim))
        self.pi3_query_pos_embed = nn.Parameter(torch.randn(*pi3_grid, feature_dim))
        self.pi3_feature_head = nn.Linear(feature_dim, feature_dim)

    def forward(
        self, x: Tensor, timestep: Tensor, context: Tensor, *, predict_geometry: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        batch, horizon, _ = x.shape
        # Match GAPObsEncoder's key/value order. Only the key includes a positional embedding.
        obs_k, obs_v = context.unbind(dim=1)
        time = self.timestep_embed(self.time_encoding(timestep.expand(batch)))[:, None]
        obs_k = torch.cat((obs_k, time + self.timestep_pos_embed.weight), dim=1)
        obs_v = torch.cat((obs_v, time), dim=1)

        # Geometry queries participate in self-attention even when inference skips the Pi3 readout.
        pi3_queries = self.pi3_query_embed.flatten(0, 1).expand(batch, -1, -1)
        tokens = torch.cat((self.action_embed(x), pi3_queries), dim=1)
        query_pos = torch.cat((self.action_pos_embed.weight, self.pi3_query_pos_embed.flatten(0, 1)))

        for layer in self.transformer_decoder.layers:
            value = layer.norm1(tokens)
            query = value + query_pos
            tokens = tokens + layer.dropout1(layer.self_attn(query, query, value, need_weights=False)[0])

            query = layer.norm2(tokens) + query_pos
            tokens = tokens + layer.dropout2(layer.multihead_attn(query, obs_k, obs_v, need_weights=False)[0])

            hidden = layer.activation(layer.linear1(layer.norm3(tokens)))
            tokens = tokens + layer.dropout3(layer.linear2(layer.dropout(hidden)))

        actions = self.action_head(tokens[:, :horizon])
        if predict_geometry:
            return actions, self.pi3_feature_head(tokens[:, horizon:])
        return actions
