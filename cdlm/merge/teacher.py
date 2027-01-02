"""Contextual teacher encoder for Semantic Embedding Merger experiments."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ContextualTeacherConfig:
    vocab_size: int
    context_length: int
    embed_dim: int
    num_layers: int = 2
    num_heads: int = 8
    ffn_multiplier: int = 4
    dropout: float = 0.1
    pad_token_id: int = 0

    def __post_init__(self):
        if min(self.vocab_size, self.context_length, self.embed_dim,
               self.num_layers, self.num_heads, self.ffn_multiplier) <= 0:
            raise ValueError("teacher dimensions and layer counts must be positive")
        if self.embed_dim % self.num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("pad_token_id must be within vocabulary")

    def to_dict(self) -> dict:
        return asdict(self)


class ContextualTeacher(nn.Module):
    """Bidirectional denoising Transformer with a tied masked-token head."""

    def __init__(self, config: ContextualTeacherConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(
            config.vocab_size, config.embed_dim, padding_idx=config.pad_token_id
        )
        self.position_embedding = nn.Embedding(
            config.context_length, config.embed_dim
        )
        self.mask_embedding = nn.Parameter(torch.empty(config.embed_dim))
        nn.init.normal_(self.mask_embedding, mean=0.0, std=0.02)
        # Independently initialize layers; cloned TransformerEncoder layers
        # can otherwise start with identical parameter values.
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=config.embed_dim,
                nhead=config.num_heads,
                dim_feedforward=config.embed_dim * config.ffn_multiplier,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(config.num_layers)
        ])
        self.output_norm = nn.LayerNorm(config.embed_dim)
        self.mlm_bias = nn.Parameter(torch.zeros(config.vocab_size))
        self.dropout = nn.Dropout(config.dropout)

    def encode(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        mask_positions: Tensor | None = None,
    ) -> Tensor:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a 2D torch.long tensor")
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must match input_ids")
        _, length = input_ids.shape
        if length > self.config.context_length:
            raise ValueError(
                f"input length {length} exceeds teacher context {self.config.context_length}"
            )
        valid = attention_mask.to(device=input_ids.device, dtype=torch.bool)
        if torch.any(~valid.any(dim=1)):
            raise ValueError("each teacher example must contain a valid token")
        if mask_positions is not None:
            if mask_positions.shape != input_ids.shape:
                raise ValueError("mask_positions must match input_ids")
            mask_positions = mask_positions.to(
                device=input_ids.device, dtype=torch.bool
            ) & valid

        positions = torch.arange(length, device=input_ids.device)
        x = self.token_embedding(input_ids)
        if mask_positions is not None:
            x = torch.where(
                mask_positions.unsqueeze(-1),
                self.mask_embedding.view(1, 1, -1).to(dtype=x.dtype),
                x,
            )
        x = self.dropout(x + self.position_embedding(positions).unsqueeze(0))
        padding_mask = ~valid
        safe_padding_mask = padding_mask.clone()
        safe_padding_mask[:, 0] &= ~safe_padding_mask.any(dim=1)
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=safe_padding_mask)
        x = self.output_norm(x)
        return x.masked_fill(~valid.unsqueeze(-1), 0.0)

    def mlm_logits(self, hidden: Tensor, selected_positions: Tensor) -> Tensor:
        if hidden.ndim != 3 or selected_positions.shape != hidden.shape[:2]:
            raise ValueError("hidden and selected_positions have incompatible shapes")
        selected = selected_positions.to(device=hidden.device, dtype=torch.bool)
        if not bool(selected.any()):
            raise ValueError("MLM requires at least one selected token")
        return F.linear(hidden[selected], self.token_embedding.weight, self.mlm_bias)

    @classmethod
    def from_tokenizer(
        cls, tokenizer, *, num_layers: int = 2, num_heads: int = 8,
        ffn_multiplier: int = 4, dropout: float = 0.1,
        target_length: int | None = None,
    ) -> "ContextualTeacher":
        source = tokenizer.config
        target_length = int(target_length or 2 * source.context_length)
        config = ContextualTeacherConfig(
            vocab_size=source.vocab_size,
            context_length=target_length,
            embed_dim=source.embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            ffn_multiplier=ffn_multiplier,
            dropout=dropout,
            pad_token_id=source.pad_token_id,
        )
        teacher = cls(config)
        with torch.no_grad():
            teacher.token_embedding.weight.copy_(
                tokenizer.encoder.token_embedding.weight.detach()
            )
            old_positions = tokenizer.encoder.position_embedding.weight.detach()
            resized = F.interpolate(
                old_positions.float().transpose(0, 1).unsqueeze(0),
                size=target_length,
                mode="linear",
                align_corners=True,
            ).squeeze(0).transpose(0, 1)
            teacher.position_embedding.weight.copy_(
                resized.to(dtype=teacher.position_embedding.weight.dtype)
            )
        return teacher

    @classmethod
    def from_checkpoint(cls, checkpoint: dict) -> "ContextualTeacher":
        if checkpoint.get("stage") != "sem_contextual_teacher_v1":
            raise ValueError("checkpoint is not a SEM contextual teacher")
        config = ContextualTeacherConfig(**checkpoint["model_config"])
        model = cls(config)
        model.load_state_dict(checkpoint["model"], strict=True)
        return model
