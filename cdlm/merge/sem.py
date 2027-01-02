"""Semantic Embedding Merger (SEM) with a fixed latent bottleneck.

SEM keeps the Perceiver-style 2x-to-1 compression interface, but exposes a
pooled semantic vector and losses for global teacher distillation plus
teacher-token coverage. The teacher helper extends a frozen CDLM encoder to
the concatenated context length by interpolating its learned position table.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from cdlm.merge.perceiver import PerceiverMemoryMerge
from cdlm.ncm_tokenizer.config import NCMTokenizerConfig, default_levels
from cdlm.ncm_tokenizer.model import Encoder


@dataclass
class SEMOutput:
    """Compressed token memory and its pooled semantic representation."""

    memory: Tensor
    valid_mask: Tensor
    pooled: Tensor


class SemanticEmbeddingMerger(nn.Module):
    """Compress two token memories into one fixed-size semantic memory.

    Inputs have shape [B, slots, D]. Each side may use the full slot budget.
    The internal Perceiver bottleneck reads up to 2*slots source vectors and
    emits [B, slots, D]. A learned attention pool exposes a single vector for
    semantic distillation/retrieval objectives.

    The operation is directional: memory is the accumulated prefix and chunk
    is the newly arriving segment.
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
        self.embed_dim = int(embed_dim)
        self.slots = int(slots)
        self.compressor = PerceiverMemoryMerge(
            embed_dim=embed_dim,
            slots=slots,
            input_layers=input_layers,
            perceiver_layers=perceiver_layers,
            num_heads=num_heads,
            ffn_multiplier=ffn_multiplier,
            dropout=dropout,
        )
        self.pool_norm = nn.LayerNorm(embed_dim)
        self.pool_score = nn.Linear(embed_dim, 1)

    def pool_memory(self, memory: Tensor, valid_mask: Tensor) -> Tensor:
        if memory.ndim != 3 or memory.shape[-1] != self.embed_dim:
            raise ValueError("memory must have shape [B, slots, embed_dim]")
        if valid_mask.shape != memory.shape[:2]:
            raise ValueError("valid_mask must match memory batch and length")
        if torch.any(~valid_mask.bool().any(dim=1)):
            raise ValueError("each memory row must contain at least one valid slot")
        scores = self.pool_score(self.pool_norm(memory)).squeeze(-1)
        scores = scores.masked_fill(~valid_mask.bool(), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores.float(), dim=1).to(memory.dtype)
        return torch.sum(memory * weights.unsqueeze(-1), dim=1)

    def forward(
        self,
        memory: Tensor,
        chunk: Tensor,
        memory_mask: Tensor,
        chunk_mask: Tensor,
    ) -> SEMOutput:
        compressed = self.compressor(
            memory, chunk, memory_mask, chunk_mask
        )
        pooled = self.pool_memory(compressed.memory, compressed.valid_mask)
        return SEMOutput(
            memory=compressed.memory,
            valid_mask=compressed.valid_mask,
            pooled=pooled,
        )


def masked_mean_pool(values: Tensor, valid_mask: Tensor) -> Tensor:
    if values.ndim != 3 or valid_mask.shape != values.shape[:2]:
        raise ValueError("values and valid_mask must have shapes [B, T, D] and [B, T]")
    weights = valid_mask.to(device=values.device, dtype=values.dtype).unsqueeze(-1)
    return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def semantic_distillation_loss(
    output: SEMOutput,
    teacher_tokens: Tensor,
    teacher_mask: Tensor,
    *,
    temperature: float = 0.07,
) -> dict[str, Tensor]:
    """Global semantic distillation, in-batch contrastive loss and token coverage.

    The teacher is detached. For each teacher token, coverage asks whether at
    least one output slot retains a similar contextual representation. This is
    a soft set-coverage objective, not exact token reconstruction.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if teacher_tokens.ndim != 3:
        raise ValueError("teacher_tokens must have shape [B, T, D]")
    if teacher_mask.shape != teacher_tokens.shape[:2]:
        raise ValueError("teacher_mask must match teacher token batch and length")
    if output.memory.shape[0] != teacher_tokens.shape[0]:
        raise ValueError("student and teacher batch sizes must match")
    if output.memory.shape[-1] != teacher_tokens.shape[-1]:
        raise ValueError("student and teacher embedding dimensions must match")

    teacher_mask = teacher_mask.to(
        device=teacher_tokens.device, dtype=torch.bool
    )
    if torch.any(~teacher_mask.any(dim=1)):
        raise ValueError("each teacher example must contain a valid token")

    student_global = F.normalize(output.pooled.float(), dim=-1)
    teacher_global = F.normalize(
        masked_mean_pool(teacher_tokens.detach().float(), teacher_mask), dim=-1
    )
    cosine = (1.0 - (student_global * teacher_global).sum(dim=-1)).mean()

    batch_size = student_global.shape[0]
    if batch_size > 1:
        logits = student_global @ teacher_global.transpose(0, 1)
        logits = logits / temperature
        labels = torch.arange(batch_size, device=logits.device)
        contrastive = (
            F.cross_entropy(logits, labels)
            + F.cross_entropy(logits.transpose(0, 1), labels)
        ) * 0.5
        retrieval = (logits.argmax(dim=1) == labels).float().mean()
    else:
        contrastive = cosine.detach() * 0.0
        retrieval = cosine.detach() * 0.0 + 1.0

    teacher_local = F.normalize(teacher_tokens.detach().float(), dim=-1)
    student_local = F.normalize(output.memory.float(), dim=-1)
    similarities = torch.bmm(teacher_local, student_local.transpose(1, 2))
    student_mask = output.valid_mask.to(
        device=similarities.device, dtype=torch.bool
    )
    if torch.any(~student_mask.any(dim=1)):
        raise ValueError("each student example must contain a valid output slot")
    similarities = similarities.masked_fill(
        ~student_mask.unsqueeze(1), torch.finfo(similarities.dtype).min
    )
    best_match = similarities.max(dim=-1).values
    coverage_similarity = best_match.masked_select(teacher_mask).mean()
    coverage = 1.0 - coverage_similarity

    total = cosine + 0.5 * contrastive + 0.25 * coverage
    return {
        "loss": total,
        "cosine_loss": cosine,
        "contrastive_loss": contrastive,
        "coverage_loss": coverage,
        "semantic_cosine": 1.0 - cosine.detach(),
        "coverage_similarity": coverage_similarity.detach(),
        "retrieval_accuracy": retrieval.detach(),
        "teacher_pooled": teacher_global.detach(),
    }


def build_long_context_teacher(
    config: NCMTokenizerConfig,
    tokenizer_model_state: dict[str, Tensor],
    target_length: int,
) -> Encoder:
    """Build a frozen teacher encoder for concatenated chunks.

    The teacher reuses the trained Fourier tokenizer encoder weights. Its
    learned positional table is linearly interpolated from the original
    context length to target_length. This is a practical in-repository
    distillation teacher, not a separately pretrained long-context model.
    """
    if target_length <= config.context_length:
        raise ValueError("target_length must exceed the tokenizer context length")
    prefix = "encoder."
    encoder_state = {
        key[len(prefix):]: value
        for key, value in tokenizer_model_state.items()
        if key.startswith(prefix)
    }
    if not encoder_state:
        raise ValueError("tokenizer checkpoint does not contain encoder weights")

    config_values = config.to_dict()
    config_values["context_length"] = int(target_length)
    config_values["levels"] = None
    config_values["codebook_sizes"] = (
        int(config.codebook_sizes[0]),
    ) * len(default_levels(target_length))
    teacher_config = NCMTokenizerConfig.from_dict(config_values)
    teacher = Encoder(teacher_config)

    position_key = "position_embedding.weight"
    if position_key not in encoder_state:
        raise ValueError("encoder checkpoint is missing position embeddings")
    old_positions = encoder_state[position_key]
    if old_positions.shape[0] != config.context_length:
        raise ValueError("checkpoint position table does not match tokenizer context")
    interpolated = F.interpolate(
        old_positions.float().transpose(0, 1).unsqueeze(0),
        size=target_length,
        mode="linear",
        align_corners=True,
    )
    encoder_state[position_key] = interpolated.squeeze(0).transpose(0, 1).to(
        dtype=old_positions.dtype
    )
    teacher.load_state_dict(encoder_state, strict=True)
    teacher.eval()
    teacher.requires_grad_(False)
    return teacher
