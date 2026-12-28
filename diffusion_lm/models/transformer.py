"""Минимальный трансформер: self-attention и cross-attention блоки (pre-LN)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, h, h, need_weights=False)[0])
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        qn, kvn = self.ln_q(q), self.ln_kv(kv)
        q = q + self.drop(self.attn(qn, kvn, kvn, need_weights=False)[0])
        q = q + self.drop(self.mlp(self.ln2(q)))
        return q


class Resampler(nn.Module):
    """Perceiver-ресемплер: обучаемые query вытягивают n_latents из скрытых состояний."""

    def __init__(self, n_latents: int, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, n_latents, d_model) / math.sqrt(d_model))
        self.cross = CrossAttentionBlock(d_model, n_heads, dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        q = self.queries.expand(h.shape[0], -1, -1)
        return self.cross(q, h)


class TransformerStack(nn.Module):
    def __init__(self, n_layers: int, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.blocks = nn.ModuleList(
            [SelfAttentionBlock(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.ln_out = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.ln_out(x)
