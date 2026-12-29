"""Continuous residual-hierarchical NCM-inspired encoder prototype.

This module intentionally implements only the encoder side of Stage 1.
The token reconstruction head is a shared diagnostic probe; it is not the
planned NCM Decoder or the final diffusion decoder.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .config import EncoderConfig


@dataclass
class EncoderOutput:
    """Outputs for every processed residual prefix."""

    latents: tuple[Tensor, ...]
    contributions: tuple[Tensor, ...]
    cumulative_representations: tuple[Tensor, ...]
    diagnostic_logits: tuple[Tensor, ...]
    initial_features: Tensor
    final_residual: Tensor
    total_latent_budget: int

    @property
    def num_levels(self) -> int:
        return len(self.latents)

    @property
    def packed_latents(self) -> Tensor:
        """Concatenate all level codes into the fixed-budget ``S`` tensor."""
        return torch.cat(self.latents, dim=1)


class ResidualLatentLevel(nn.Module):
    """Encode a residual into level codes and decode its additive contribution."""

    def __init__(self, config: EncoderConfig, latent_count: int) -> None:
        super().__init__()
        d_model = config.d_model
        self.latent_queries = nn.Parameter(torch.empty(1, latent_count, d_model))
        nn.init.normal_(self.latent_queries, mean=0.0, std=0.02)
        # Learned queries bypass the input embedding/encoder LayerNorm. Normalize
        # them before attention so their small initialization does not produce
        # near-zero QK scores and almost-uniform attention over the source tokens.
        self.read_query_norm = nn.LayerNorm(d_model)

        self.read_attention = nn.MultiheadAttention(
            d_model, config.n_heads, dropout=config.dropout, batch_first=True
        )
        self.read_norm = nn.LayerNorm(d_model)
        level_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.latent_processor = nn.TransformerEncoder(
            level_layer, num_layers=config.level_layers, enable_nested_tensor=False
        )

        # Learned positional queries expand this level's compact code back to
        # the common token-feature grid, so every delta has the same shape as z.
        self.write_queries = nn.Parameter(
            torch.empty(1, config.max_seq_len, d_model)
        )
        nn.init.normal_(self.write_queries, mean=0.0, std=0.02)
        # As above, normalize learned positional queries before cross-attention.
        # This gives the queries a useful scale for selecting among latent slots.
        self.write_query_norm = nn.LayerNorm(d_model)
        self.write_attention = nn.MultiheadAttention(
            d_model, config.n_heads, dropout=config.dropout, batch_first=True
        )
        self.write_norm = nn.LayerNorm(d_model)
        self.write_mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(2 * d_model, d_model),
        )
        # A small learnable initial contribution scale helps keep early residual
        # subtraction well-conditioned; the model can learn a different scale.
        self.delta_scale = nn.Parameter(torch.tensor(0.1))

    def forward(
        self, residual: Tensor, padding_mask: Tensor, valid_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        batch_size, seq_len, _ = residual.shape
        queries = self.latent_queries.expand(batch_size, -1, -1)
        read, _ = self.read_attention(
            self.read_query_norm(queries),
            residual,
            residual,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        latents = self.latent_processor(self.read_norm(queries + read))

        write_queries = self.write_queries[:, :seq_len].expand(batch_size, -1, -1)
        decoded, _ = self.write_attention(
            self.write_query_norm(write_queries), latents, latents, need_weights=False
        )
        contribution = self.write_norm(write_queries + decoded)
        contribution = self.delta_scale * self.write_mlp(contribution)
        contribution = contribution.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        return latents, contribution


class DiagnosticTokenHead(nn.Module):
    """Shared non-autoregressive probe used only to score encoder prefixes."""

    def __init__(self, config: EncoderConfig, token_embedding: nn.Embedding) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.contextualize = nn.TransformerEncoder(
            layer, num_layers=config.diagnostic_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.output_projection = nn.Linear(config.d_model, config.vocab_size, bias=True)
        # Tied weights reduce prototype size and make the probe's output space
        # consistent with the encoder's token embedding table.
        self.output_projection.weight = token_embedding.weight

    def forward(self, features: Tensor, padding_mask: Tensor) -> Tensor:
        hidden = self.contextualize(features, src_key_padding_mask=padding_mask)
        return self.output_projection(self.norm(hidden))


class ResidualNCMEncoder(nn.Module):
    """NCM-inspired continuous encoder with a fixed total latent-vector budget.

    Given token IDs, the model first computes a contextual feature sequence
    ``z``. Each coarse-to-fine level reads the current residual, emits a compact
    code ``S_k``, expands it to a contribution ``delta_k`` and subtracts that
    contribution from the residual. Prefix sums are returned as ``Z_k``.

    ```latent_counts`` is fixed by configuration, independent of input length.
    Calling with `num_levels=k` returns only the first k levels, useful for
    prefix-depth training and evaluation.
    """
    def __init__(self, config: EncoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or EncoderConfig()
        cfg = self.config

        self.token_embedding = nn.Embedding(
            cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_token_id
        )
        self.input_position_embedding = nn.Parameter(
            torch.empty(1, cfg.max_seq_len, cfg.d_model)
        )
        nn.init.normal_(self.input_position_embedding, mean=0.0, std=0.02)

        input_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.input_encoder = nn.TransformerEncoder(
            input_layer, num_layers=cfg.input_layers, enable_nested_tensor=False
        )
        self.input_norm = nn.LayerNorm(cfg.d_model)

        self.levels = nn.ModuleList(
            ResidualLatentLevel(cfg, count) for count in cfg.latent_counts
        )
        self.diagnostic_head = DiagnosticTokenHead(cfg, self.token_embedding)

    @property
    def total_latent_budget(self) -> int:
        return self.config.total_latent_budget

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        num_levels: int | None = None,
    ) -> EncoderOutput:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must have shape [batch, length], got {tuple(input_ids.shape)}")
        if input_ids.dtype != torch.long:
            raise TypeError(f"input_ids must have dtype torch.long, got {input_ids.dtype}")
        batch_size, seq_len = input_ids.shape
        if batch_size == 0 or seq_len == 0:
            raise ValueError("input_ids must have non-empty batch and sequence dimensions")
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"sequence length {seq_len} exceeds max_seq_len={self.config.max_seq_len}")
        # Out-of-range IDs are reported by nn.Embedding. Avoid min/max checks
        # here because converting a CUDA tensor to a Python scalar would force
        # a device synchronization on every training step.

        if attention_mask is None:
            valid_mask = input_ids.ne(self.config.pad_token_id)
        else:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask must have the same [batch, length] shape as input_ids")
            valid_mask = attention_mask.to(device=input_ids.device, dtype=torch.bool)
        padding_mask = ~valid_mask
        # MultiheadAttention/Transformer produce NaNs for a row whose keys are
        # all masked. For an all-padding row, unmask one dummy position; its
        # contribution remains zero and the diagnostic loss ignores its tokens.
        padding_mask = padding_mask.clone()
        padding_mask[:, 0] = padding_mask[:, 0] & valid_mask.any(dim=1)

        if num_levels is None:
            num_levels = len(self.levels)
        if not 1 <= num_levels <= len(self.levels):
            raise ValueError(f"num_levels must be in [1, {len(self.levels)}], got {num_levels}")

        positions = self.input_position_embedding[:, :seq_len]
        initial = self.token_embedding(input_ids) + positions
        initial = self.input_norm(
            self.input_encoder(initial, src_key_padding_mask=padding_mask)
        )

        residual = initial
        cumulative = torch.zeros_like(initial)
        latent_codes: list[Tensor] = []
        contributions: list[Tensor] = []
        cumulative_representations: list[Tensor] = []
        diagnostic_logits: list[Tensor] = []

        for level in self.levels[:num_levels]:
            code, delta = level(residual, padding_mask, valid_mask)
            residual = residual - delta
            cumulative = cumulative + delta

            latent_codes.append(code)
            contributions.append(delta)
            cumulative_representations.append(cumulative)
            diagnostic_logits.append(self.diagnostic_head(cumulative, padding_mask))

        return EncoderOutput(
            latents=tuple(latent_codes),
            contributions=tuple(contributions),
            cumulative_representations=tuple(cumulative_representations),
            diagnostic_logits=tuple(diagnostic_logits),
            initial_features=initial,
            final_residual=residual,
            total_latent_budget=self.total_latent_budget,
        )
