"""Perceiver-style compression for two independently encoded CDLM memories.

Each input may occupy the full context window. The merger therefore reads up to
2 * slots source vectors and always emits exactly slots output vectors. Unlike
the previous SRM prototype, there is no special-case copy route and no
untrained overflow branch: every example follows the same differentiable path.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class PerceiverMergeOutput:
    """Fixed-budget merged memory and its valid output prefix."""

    memory: Tensor
    valid_mask: Tensor


class PerceiverCompressionBlock(nn.Module):
    """Update learned output slots by latent self-attention and source reads."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ffn_multiplier: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.latent_self_norm = nn.LayerNorm(embed_dim)
        self.latent_self_attention = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_query_norm = nn.LayerNorm(embed_dim)
        self.source_norm = nn.LayerNorm(embed_dim)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(embed_dim)
        hidden = embed_dim * ffn_multiplier
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        latents: Tensor,
        source: Tensor,
        source_mask: Tensor,
        output_mask: Tensor,
    ) -> Tensor:
        query = self.latent_self_norm(latents)
        attended, _ = self.latent_self_attention(
            query,
            query,
            query,
            key_padding_mask=~output_mask,
            need_weights=False,
        )
        latents = latents + self.dropout(attended)

        query = self.cross_query_norm(latents)
        context = self.source_norm(source)
        attended, _ = self.cross_attention(
            query,
            context,
            context,
            key_padding_mask=~source_mask,
            need_weights=False,
        )
        latents = latents + self.dropout(attended)
        latents = latents + self.ffn(self.ffn_norm(latents))
        return latents


class PerceiverMemoryMerge(nn.Module):
    """Compress two ordered memories of length <= slots into one fixed memory.

    Args:
        embed_dim: Feature size of each input latent.
        slots: Maximum input length per side and fixed output length.
        input_layers: Bidirectional mixing layers over the concatenated 2*slots
            source vectors.
        perceiver_layers: Number of learned-latent read/update blocks.
        num_heads: Attention heads in all transformer blocks.
        ffn_multiplier: Feed-forward hidden width multiplier.
        dropout: Attention and residual dropout.

    Inputs are ordered as (memory, chunk). Learned role embeddings distinguish
    the accumulated prefix from the newly arriving suffix; local positions are
    represented separately for each side. The output is always [B, slots, D].
    Rows with fewer than slots total valid input vectors receive a right-padded
    output mask. Rows with more than slots inputs use all output slots.

    This module only defines the differentiable merge operator. Its semantic
    quality depends on training against a task that requires retaining both
    inputs; shape/gradient tests do not establish that quality.
    """

    def __init__(
        self,
        embed_dim: int = 384,
        slots: int = 128,
        *,
        input_layers: int = 1,
        perceiver_layers: int = 2,
        num_heads: int = 8,
        ffn_multiplier: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if min(embed_dim, slots, input_layers, perceiver_layers, num_heads, ffn_multiplier) <= 0:
            raise ValueError("all dimensions and layer counts must be positive")
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.embed_dim = int(embed_dim)
        self.slots = int(slots)
        self.max_source_length = 2 * self.slots

        self.local_position = nn.Parameter(torch.empty(1, slots, embed_dim))
        self.memory_role = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.chunk_role = nn.Parameter(torch.empty(1, 1, embed_dim))
        nn.init.normal_(self.local_position, mean=0.0, std=0.02)
        nn.init.normal_(self.memory_role, mean=0.0, std=0.02)
        nn.init.normal_(self.chunk_role, mean=0.0, std=0.02)

        self.source_input_norm = nn.LayerNorm(embed_dim)
        input_block = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * ffn_multiplier,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.source_mixer = nn.TransformerEncoder(
            input_block,
            num_layers=input_layers,
            enable_nested_tensor=False,
        )

        self.latent_queries = nn.Parameter(torch.empty(1, slots, embed_dim))
        self.latent_positions = nn.Parameter(torch.empty(1, slots, embed_dim))
        nn.init.normal_(self.latent_queries, mean=0.0, std=0.02)
        nn.init.normal_(self.latent_positions, mean=0.0, std=0.02)

        self.compression_blocks = nn.ModuleList(
            PerceiverCompressionBlock(
                embed_dim, num_heads, ffn_multiplier, dropout
            )
            for _ in range(perceiver_layers)
        )
        self.output_norm = nn.LayerNorm(embed_dim)

    @staticmethod
    def _validate_prefix_mask(mask: Tensor, batch: int, slots: int, name: str) -> Tensor:
        if mask.shape != (batch, slots):
            raise ValueError(f"{name} must have shape [B, slots]")
        mask = mask.to(dtype=torch.bool)
        lengths = mask.sum(dim=1)
        positions = torch.arange(slots, device=mask.device).unsqueeze(0)
        if not torch.equal(mask, positions < lengths.unsqueeze(1)):
            raise ValueError(f"{name} must be a right-padded prefix mask")
        return mask

    def forward(
        self,
        memory: Tensor,
        chunk: Tensor,
        memory_mask: Tensor,
        chunk_mask: Tensor,
    ) -> PerceiverMergeOutput:
        if memory.ndim != 3 or chunk.ndim != 3:
            raise ValueError("memory and chunk must have shape [B, slots, embed_dim]")
        if memory.shape != chunk.shape:
            raise ValueError("memory and chunk must have identical shapes")
        batch, slots, dim = memory.shape
        if (slots, dim) != (self.slots, self.embed_dim):
            raise ValueError(
                f"expected each input to have shape [B, {self.slots}, {self.embed_dim}], "
                f"got {tuple(memory.shape)}"
            )
        if memory.device != chunk.device:
            raise ValueError("memory and chunk must be on the same device")

        memory_mask = self._validate_prefix_mask(
            memory_mask.to(memory.device), batch, slots, "memory_mask"
        )
        chunk_mask = self._validate_prefix_mask(
            chunk_mask.to(memory.device), batch, slots, "chunk_mask"
        )
        memory_lengths = memory_mask.sum(dim=1)
        chunk_lengths = chunk_mask.sum(dim=1)
        total_lengths = memory_lengths + chunk_lengths
        if torch.any(total_lengths == 0):
            raise ValueError("each example must contain at least one valid input vector")

        local_position = self.local_position.to(dtype=memory.dtype)
        memory_source = memory + local_position + self.memory_role.to(dtype=memory.dtype)
        chunk_source = chunk + local_position + self.chunk_role.to(dtype=chunk.dtype)
        source = torch.cat((memory_source, chunk_source), dim=1)
        source_mask = torch.cat((memory_mask, chunk_mask), dim=1)

        # The source mixer can handle a fully masked half because the other
        # input is required to contain at least one valid vector.
        source = self.source_input_norm(source)
        source = self.source_mixer(source, src_key_padding_mask=~source_mask)

        output_positions = torch.arange(self.slots, device=memory.device).unsqueeze(0)
        output_lengths = total_lengths.clamp(max=self.slots)
        output_mask = output_positions < output_lengths.unsqueeze(1)

        latents = (
            self.latent_queries.to(dtype=memory.dtype)
            + self.latent_positions.to(dtype=memory.dtype)
        ).expand(batch, -1, -1)
        for block in self.compression_blocks:
            latents = block(latents, source, source_mask, output_mask)

        merged = self.output_norm(latents)
        merged = merged.masked_fill(~output_mask.unsqueeze(-1), 0.0)
        return PerceiverMergeOutput(memory=merged, valid_mask=output_mask)
