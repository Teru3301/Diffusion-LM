"""Non-autoregressive 2x-context text probe for Merge experiments.

This is an experimental readout, not the CDLM Diffusion Decoder. It allows a
single fixed-size merged memory to be evaluated against the concatenation of
two full-length input chunks (up to 2 * context_length target tokens).
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class MergeReadoutBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ffn_multiplier: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.cross_query_norm = nn.LayerNorm(embed_dim)
        self.memory_norm = nn.LayerNorm(embed_dim)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.self_norm = nn.LayerNorm(embed_dim)
        self.self_attention = nn.MultiheadAttention(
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
        queries: Tensor,
        memory: Tensor,
        memory_mask: Tensor,
        target_mask: Tensor,
    ) -> Tensor:
        query = self.cross_query_norm(queries)
        context = self.memory_norm(memory)
        attended, _ = self.cross_attention(
            query,
            context,
            context,
            key_padding_mask=~memory_mask,
            need_weights=False,
        )
        queries = queries + self.dropout(attended)

        query = self.self_norm(queries)
        attended, _ = self.self_attention(
            query,
            query,
            query,
            key_padding_mask=~target_mask,
            need_weights=False,
        )
        queries = queries + self.dropout(attended)
        queries = queries + self.ffn(self.ffn_norm(queries))
        return queries


class MergeTextReadout(nn.Module):
    """Decode 1-2 chunks from a fixed latent memory using bidirectional queries.

    The output length can be up to 2 * input_slots, so the readout can score the
    full concatenation of two independently encoded input chunks even though
    the Merge output itself is restricted to input_slots vectors.
    """

    def __init__(
        self,
        embed_dim: int,
        vocab_size: int,
        max_output_length: int,
        *,
        num_layers: int = 2,
        num_heads: int = 8,
        ffn_multiplier: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if min(embed_dim, vocab_size, max_output_length, num_layers, num_heads, ffn_multiplier) <= 0:
            raise ValueError("all dimensions and layer counts must be positive")
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.embed_dim = int(embed_dim)
        self.vocab_size = int(vocab_size)
        self.max_output_length = int(max_output_length)
        self.target_queries = nn.Parameter(
            torch.empty(1, max_output_length, embed_dim)
        )
        self.target_positions = nn.Parameter(
            torch.empty(1, max_output_length, embed_dim)
        )
        nn.init.normal_(self.target_queries, mean=0.0, std=0.02)
        nn.init.normal_(self.target_positions, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList(
            MergeReadoutBlock(embed_dim, num_heads, ffn_multiplier, dropout)
            for _ in range(num_layers)
        )
        self.output_norm = nn.LayerNorm(embed_dim)
        self.output_projection = nn.Linear(embed_dim, vocab_size)

    def forward(
        self,
        memory: Tensor,
        memory_mask: Tensor,
        target_mask: Tensor,
    ) -> Tensor:
        if memory.ndim != 3 or memory.shape[-1] != self.embed_dim:
            raise ValueError("memory must have shape [B, memory_length, embed_dim]")
        batch, memory_length, _ = memory.shape
        if memory_mask.shape != (batch, memory_length):
            raise ValueError("memory_mask must match memory batch and length")
        if target_mask.ndim != 2 or target_mask.shape[0] != batch:
            raise ValueError("target_mask must have shape [B, target_length]")
        target_length = target_mask.shape[1]
        if not 0 < target_length <= self.max_output_length:
            raise ValueError(
                f"target_length must be in [1, {self.max_output_length}]"
            )

        memory_mask = memory_mask.to(device=memory.device, dtype=torch.bool)
        target_mask = target_mask.to(device=memory.device, dtype=torch.bool)
        if torch.any(~memory_mask.any(dim=1)):
            raise ValueError("each memory row must contain at least one valid vector")
        if torch.any(~target_mask.any(dim=1)):
            raise ValueError("each target row must contain at least one valid token")

        queries = (
            self.target_queries[:, :target_length]
            + self.target_positions[:, :target_length]
        ).expand(batch, -1, -1)
        for block in self.blocks:
            queries = block(queries, memory, memory_mask, target_mask)
        return self.output_projection(self.output_norm(queries))
