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
        batch_size, horizon, _ = x.shape

        # The timestep joins the observation tokens with its position on the key only.
        obs_k, obs_v = context.unbind(dim=1)
        time_features = self.time_encoding(timestep.expand(batch_size))
        time_token = self.timestep_embed(time_features)[:, None]
        obs_k = torch.cat((obs_k, time_token + self.timestep_pos_embed.weight), dim=1)
        obs_v = torch.cat((obs_v, time_token), dim=1)

        # Geometry queries participate in self-attention even when inference skips the Pi3 readout.
        pi3_queries = self.pi3_query_embed.flatten(0, 1).expand(batch_size, -1, -1)
        tokens = torch.cat((self.action_embed(x), pi3_queries), dim=1)
        pi3_pos = self.pi3_query_pos_embed.flatten(0, 1)
        query_pos = torch.cat((self.action_pos_embed.weight, pi3_pos))

        for layer in self.transformer_decoder.layers:
            value = layer.norm1(tokens)
            qk = value + query_pos
            update = layer.self_attn(qk, qk, value, need_weights=False)[0]
            tokens = tokens + layer.dropout1(update)

            query = layer.norm2(tokens) + query_pos
            update = layer.multihead_attn(query, obs_k, obs_v, need_weights=False)[0]
            tokens = tokens + layer.dropout2(update)

            update = layer.norm3(tokens)
            update = layer.activation(layer.linear1(update))
            update = layer.linear2(layer.dropout(update))
            tokens = tokens + layer.dropout3(update)

        actions = self.action_head(tokens[:, :horizon])
        if predict_geometry:
            return actions, self.pi3_feature_head(tokens[:, horizon:])
        return actions
