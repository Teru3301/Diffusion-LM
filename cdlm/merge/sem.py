"""Semantic Embedding Merger (SEM) with a fixed latent bottleneck."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from cdlm.merge.perceiver import PerceiverMemoryMerge


@dataclass
class SEMOutput:
    """Compressed token memory and its pooled semantic representation."""
    memory: Tensor
    valid_mask: Tensor
    pooled: Tensor


class SemanticEmbeddingMerger(nn.Module):
    """Compress two token memories into one fixed-size semantic memory.

    Inputs have shape [B, slots, D]. Each side may use the full slot budget.
    A Perceiver bottleneck reads up to 2*slots source vectors and emits
    [B, slots, D]. A learned attention pool exposes a single retrieval vector.
    The operation is directional: memory is accumulated context, chunk is new.
    """

    def __init__(
        self, embed_dim: int = 384, slots: int = 128, *,
        input_layers: int = 1, perceiver_layers: int = 2,
        num_heads: int = 8, ffn_multiplier: int = 4, dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.slots = int(slots)
        self.compressor = PerceiverMemoryMerge(
            embed_dim=embed_dim, slots=slots,
            input_layers=input_layers, perceiver_layers=perceiver_layers,
            num_heads=num_heads, ffn_multiplier=ffn_multiplier, dropout=dropout,
        )
        self.pool_norm = nn.LayerNorm(embed_dim)
        self.pool_score = nn.Linear(embed_dim, 1)

    def pool_memory(self, memory: Tensor, valid_mask: Tensor) -> Tensor:
        if memory.ndim != 3 or memory.shape[-1] != self.embed_dim:
            raise ValueError("memory must have shape [B, slots, embed_dim]")
        if valid_mask.shape != memory.shape[:2]:
            raise ValueError("valid_mask must match memory batch and length")
        valid_mask = valid_mask.bool()
        if torch.any(~valid_mask.any(dim=1)):
            raise ValueError("each memory row must contain at least one valid slot")
        scores = self.pool_score(self.pool_norm(memory)).squeeze(-1)
        scores = scores.masked_fill(~valid_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores.float(), dim=1).to(memory.dtype)
        return torch.sum(memory * weights.unsqueeze(-1), dim=1)

    def forward(
        self, memory: Tensor, chunk: Tensor,
        memory_mask: Tensor, chunk_mask: Tensor,
    ) -> SEMOutput:
        compressed = self.compressor(memory, chunk, memory_mask, chunk_mask)
        pooled = self.pool_memory(compressed.memory, compressed.valid_mask)
        return SEMOutput(compressed.memory, compressed.valid_mask, pooled)


def masked_mean_pool(values: Tensor, valid_mask: Tensor) -> Tensor:
    if values.ndim != 3 or valid_mask.shape != values.shape[:2]:
        raise ValueError("values and valid_mask must have shapes [B, T, D] and [B, T]")
    weights = valid_mask.to(device=values.device, dtype=values.dtype).unsqueeze(-1)
    return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def _multi_positive_contrastive_loss(
    logits: Tensor, positive_mask: Tensor
) -> Tensor:
    """Cross entropy where every item from the same article is a positive."""
    if logits.ndim != 2 or positive_mask.shape != logits.shape:
        raise ValueError("logits and positive_mask must have matching 2D shapes")
    positive_mask = positive_mask.to(device=logits.device, dtype=torch.bool)
    if torch.any(~positive_mask.any(dim=1)):
        raise ValueError("every contrastive row must have at least one positive")
    log_denominator = torch.logsumexp(logits, dim=1)
    log_numerator = torch.logsumexp(
        logits.masked_fill(~positive_mask, torch.finfo(logits.dtype).min), dim=1
    )
    return (log_denominator - log_numerator).mean()


def semantic_distillation_loss(
    output: SEMOutput, teacher_tokens: Tensor, teacher_mask: Tensor, *,
    temperature: float = 0.07, negative_bank: Tensor | None = None,
    group_ids: Tensor | None = None,
    negative_bank_groups: Tensor | None = None,
) -> dict[str, Tensor]:
    """Semantic distillation with article-aware multi-positive contrastive loss.

    When group IDs are supplied, examples from the same article are positives,
    not false negatives. The detached queue is masked by article ID as well.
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

    batch_size = output.memory.shape[0]
    if group_ids is not None:
        if group_ids.shape != (batch_size,):
            raise ValueError("group_ids must have shape [B]")
        group_ids = group_ids.to(device=teacher_tokens.device, dtype=torch.long)

    teacher_mask = teacher_mask.to(device=teacher_tokens.device, dtype=torch.bool)
    if torch.any(~teacher_mask.any(dim=1)):
        raise ValueError("each teacher example must contain a valid token")

    student_global = F.normalize(output.pooled.float(), dim=-1)
    teacher_global = F.normalize(
        masked_mean_pool(teacher_tokens.detach().float(), teacher_mask), dim=-1
    )
    cosine = (1.0 - (student_global * teacher_global).sum(dim=-1)).mean()

    if group_ids is None:
        positive_mask = torch.eye(
            batch_size, device=student_global.device, dtype=torch.bool
        )
    else:
        positive_mask = group_ids[:, None].eq(group_ids[None, :])

    forward_logits = (student_global @ teacher_global.transpose(0, 1)) / temperature
    if batch_size > 1:
        forward_loss = _multi_positive_contrastive_loss(
            forward_logits, positive_mask
        )
        reverse_logits = (
            teacher_global @ student_global.transpose(0, 1)
        ) / temperature
        reverse_loss = _multi_positive_contrastive_loss(
            reverse_logits, positive_mask.transpose(0, 1)
        )
    else:
        forward_loss = None
        reverse_loss = None

    has_queue_negatives = negative_bank is not None and negative_bank.numel() > 0
    if has_queue_negatives:
        bank = F.normalize(
            negative_bank.detach().to(student_global.device).float(), dim=-1
        )
        if bank.ndim != 2 or bank.shape[-1] != student_global.shape[-1]:
            raise ValueError("negative_bank must have shape [N, D]")
        bank_logits = (student_global @ bank.transpose(0, 1)) / temperature
        if group_ids is not None and negative_bank_groups is not None:
            bank_groups = negative_bank_groups.to(
                device=student_global.device, dtype=torch.long
            )
            if bank_groups.shape != (bank.shape[0],):
                raise ValueError("negative_bank_groups must have shape [N]")
            same_article = group_ids[:, None].eq(bank_groups[None, :])
            bank_logits = bank_logits.masked_fill(
                same_article, torch.finfo(bank_logits.dtype).min
            )
        forward_logits = torch.cat((forward_logits, bank_logits), dim=1)
    forward_positive = torch.cat(
        (positive_mask, torch.zeros(
            (batch_size, forward_logits.shape[1] - batch_size),
            device=student_global.device, dtype=torch.bool,
        )),
        dim=1,
    )
    if batch_size > 1:
        queued_forward_loss = _multi_positive_contrastive_loss(
            forward_logits, forward_positive
        )
        contrastive = 0.5 * (queued_forward_loss + reverse_loss)
    elif has_queue_negatives:
        contrastive = _multi_positive_contrastive_loss(
            forward_logits, forward_positive
        )
    else:
        contrastive = cosine.detach() * 0.0

    teacher_local = F.normalize(teacher_tokens.detach().float(), dim=-1)
    student_local = F.normalize(output.memory.float(), dim=-1)
    similarities = torch.bmm(teacher_local, student_local.transpose(1, 2))
    student_mask = output.valid_mask.to(device=similarities.device, dtype=torch.bool)
    if torch.any(~student_mask.any(dim=1)):
        raise ValueError("each student example must contain a valid output slot")
    similarities = similarities.masked_fill(
        ~student_mask.unsqueeze(1), torch.finfo(similarities.dtype).min
    )
    best_match = similarities.max(dim=-1).values
    coverage_similarity = best_match.masked_select(teacher_mask).mean()
    coverage = 1.0 - coverage_similarity

    return {
        "loss": cosine + 0.5 * contrastive + 0.25 * coverage,
        "cosine_loss": cosine,
        "contrastive_loss": contrastive,
        "coverage_loss": coverage,
        "semantic_cosine": 1.0 - cosine.detach(),
        "coverage_similarity": coverage_similarity.detach(),
        "teacher_pooled": teacher_global.detach(),
        "student_pooled": student_global,
    }
