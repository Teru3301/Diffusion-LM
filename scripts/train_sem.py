#!/usr/bin/env python3
"""Train Semantic Embedding Merger against a pretrained contextual teacher."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cdlm.merge.sem import (
    SEMOutput,
    SemanticEmbeddingMerger,
    semantic_distillation_loss,
)
from cdlm.merge.teacher import ContextualTeacher
from scripts.train_merge_perceiver import (
    PackedSentenceChunkPairDataset,
    autocast_context,
    choose_device,
    collate_sentence_pairs,
    load_frozen_tokenizer,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-checkpoint", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("data/ncm-wikipedia-ru-128"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/merge-sentences-128"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/sem-128-contextual-teacher"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--compare-checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--save-selected-checkpoint", type=Path, default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=32, help="0 evaluates the full validation split")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--min-learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--contrastive-weight", type=float, default=0.5)
    parser.add_argument("--coverage-weight", type=float, default=0.25)
    parser.add_argument("--commitment-weight", type=float, default=0.25)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--contrastive-queue-size", type=int, default=2048)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--input-layers", type=int, default=1)
    parser.add_argument("--perceiver-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ffn-multiplier", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    positive = (
        "batch_size", "grad_accum_steps", "steps", "eval_steps",
        "input_layers", "perceiver_layers", "num_heads", "ffn_multiplier",
    )
    for name in positive:
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.num_workers < 0 or args.warmup_steps < 0 or args.eval_batches < 0:
        parser.error("workers, warmup and eval-batches must be non-negative")
    if args.contrastive_queue_size < 0:
        parser.error("--contrastive-queue-size cannot be negative")
    if args.learning_rate <= 0 or not 0 <= args.min_learning_rate < args.learning_rate:
        parser.error("invalid learning-rate settings")
    if args.weight_decay < 0 or args.max_grad_norm <= 0:
        parser.error("invalid weight decay or gradient norm")
    if min(args.contrastive_weight, args.coverage_weight, args.commitment_weight) < 0:
        parser.error("loss weights must be non-negative")
    if args.temperature <= 0 or not 0 <= args.dropout < 1:
        parser.error("invalid temperature or dropout")
    if args.eval_only and args.checkpoint is None:
        parser.error("--eval-only requires --checkpoint")
    if not args.eval_only and (args.checkpoint is not None or args.compare_checkpoint or args.save_selected_checkpoint):
        parser.error("checkpoint comparison options require --eval-only")
    if args.save_selected_checkpoint is not None and not args.compare_checkpoint:
        parser.error("--save-selected-checkpoint requires at least one --compare-checkpoint")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class TeacherNegativeQueue:
    """Detached teacher embeddings paired with their source article IDs."""

    def __init__(self, capacity: int, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.values = torch.empty((0, 0), device=device)
        self.group_ids = torch.empty((0,), dtype=torch.long, device=device)

    def bank(self):
        if not self.values.numel():
            return None, None
        return self.values, self.group_ids

    @torch.no_grad()
    def enqueue(self, embeddings: torch.Tensor, group_ids: torch.Tensor):
        if self.capacity == 0:
            return
        values = torch.nn.functional.normalize(
            embeddings.detach().to(self.device, dtype=torch.float32), dim=-1
        )
        groups = group_ids.detach().to(self.device, dtype=torch.long)
        if not self.values.numel():
            self.values = values[-self.capacity:].clone()
            self.group_ids = groups[-self.capacity:].clone()
        else:
            self.values = torch.cat((self.values, values), dim=0)[-self.capacity:]
            self.group_ids = torch.cat((self.group_ids, groups), dim=0)[-self.capacity:]


class ArticleAwarePairDataset(Dataset):
    """Attach the article ID to every packed 128+128 pair."""

    def __init__(self, data_dir: Path, split: str, *, context_length: int):
        self.base = PackedSentenceChunkPairDataset(
            data_dir, split, context_length=context_length
        )
        sentence_groups = self.base.sentences.group_ids
        if sentence_groups is None:
            raise RuntimeError("article group IDs are required for SEM training")
        self.group_ids = [
            int(sentence_groups[left_indices[0]])
            for left_indices, _ in self.base.pairs
        ]

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        left, right = self.base[index]
        return left, right, self.group_ids[index]


def collate_semantic_sentence_pairs(rows, *, pad_token_id: int, context_length: int):
    pairs = [(row[0], row[1]) for row in rows]
    left, right, target = collate_sentence_pairs(
        pairs, pad_token_id=pad_token_id, context_length=context_length
    )
    group_ids = torch.tensor([row[2] for row in rows], dtype=torch.long)
    return left, right, target, group_ids


def build_model(config, args):
    return SemanticEmbeddingMerger(
        embed_dim=config.embed_dim,
        slots=config.context_length,
        input_layers=args.input_layers,
        perceiver_layers=args.perceiver_layers,
        num_heads=args.num_heads,
        ffn_multiplier=args.ffn_multiplier,
        dropout=args.dropout,
    )


def load_teacher(path: Path, *, tokenizer_sha256: str, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("stage") != "sem_contextual_teacher_v1":
        raise RuntimeError("teacher checkpoint is not a SEM contextual teacher")
    if checkpoint.get("tokenizer_checkpoint_sha256") != tokenizer_sha256:
        raise RuntimeError("teacher was trained with a different Fourier tokenizer checkpoint")
    teacher = ContextualTeacher.from_checkpoint(checkpoint).to(device).eval()
    teacher.requires_grad_(False)
    return teacher, checkpoint


def forward_batch(
    tokenizer, teacher, merger, left_ids, right_ids, target_ids, *,
    pad_token_id, device, amp_enabled, temperature,
    contrastive_weight, coverage_weight, commitment_weight,
    group_ids=None, negative_bank=None, negative_bank_groups=None,
):
    left_ids = left_ids.to(device, non_blocking=True)
    right_ids = right_ids.to(device, non_blocking=True)
    target_ids = target_ids.to(device, non_blocking=True)
    group_ids = group_ids.to(device, non_blocking=True) if group_ids is not None else None
    left_mask = left_ids.ne(pad_token_id)
    right_mask = right_ids.ne(pad_token_id)
    target_mask = target_ids.ne(pad_token_id)

    with torch.no_grad():
        left_indices, left_latents = tokenizer.encode_latents(left_ids, left_mask)
        right_indices, right_latents = tokenizer.encode_latents(right_ids, right_mask)
        with autocast_context(device, amp_enabled):
            teacher_tokens = teacher.encode(target_ids, target_mask)

    with autocast_context(device, amp_enabled):
        output = merger(
            left_latents.float(), right_latents.float(), left_mask, right_mask
        )
        quantized, quantized_indices, commitment = tokenizer.quantize_latents(
            output.memory, output.valid_mask
        )
        quantized_output = SEMOutput(
            memory=quantized,
            valid_mask=output.valid_mask,
            pooled=merger.pool_memory(quantized, output.valid_mask),
        )
        components = semantic_distillation_loss(
            quantized_output, teacher_tokens, target_mask,
            temperature=temperature,
            negative_bank=negative_bank,
            group_ids=group_ids,
            negative_bank_groups=negative_bank_groups,
        )
        loss = (
            components["cosine_loss"]
            + contrastive_weight * components["contrastive_loss"]
            + coverage_weight * components["coverage_loss"]
            + commitment_weight * commitment
        )

        combined_inputs = torch.cat(
            (left_latents.float(), right_latents.float()), dim=1
        )
        combined_mask = torch.cat((left_mask, right_mask), dim=1)
        input_weights = combined_mask.unsqueeze(-1).to(combined_inputs.dtype)
        input_pooled = (
            (combined_inputs * input_weights).sum(dim=1)
            / combined_mask.sum(dim=1, keepdim=True).clamp_min(1)
        )
        input_pooled = torch.nn.functional.normalize(input_pooled, dim=-1)
        baseline_cosine = (
            input_pooled * components["teacher_pooled"]
        ).sum(dim=-1).mean()

    combined_inputs = torch.cat((left_latents.float(), right_latents.float()), dim=1)
    combined_mask = torch.cat((left_mask, right_mask), dim=1)
    combined_pq_indices = torch.cat((left_indices, right_indices), dim=1)

    return {
        "loss": loss,
        "semantic_cosine": components["semantic_cosine"],
        "coverage_similarity": components["coverage_similarity"],
        "student_pooled": components["student_pooled"].detach(),
        "teacher_pooled": components["teacher_pooled"],
        "input_pooled": input_pooled.detach(),
        "input_mean_cosine": baseline_cosine.detach(),
        "commitment_loss": commitment.detach(),
        "student_slots": quantized_output.memory.detach(),
        "student_slot_mask": quantized_output.valid_mask.detach(),
        "teacher_tokens": teacher_tokens.detach(),
        "teacher_mask": target_mask.detach(),
        "pq_indices": quantized_indices.detach(),
        "source_slots": combined_inputs.detach(),
        "source_slot_mask": combined_mask.detach(),
        "source_pq_indices": combined_pq_indices.detach(),
    }


def _multi_positive_loss(logits: torch.Tensor, positive_mask: torch.Tensor) -> torch.Tensor:
    positive_mask = positive_mask.to(device=logits.device, dtype=torch.bool)
    if torch.any(~positive_mask.any(dim=1)):
        raise ValueError("each retrieval query must have at least one positive")
    denominator = torch.logsumexp(logits, dim=1)
    numerator = torch.logsumexp(
        logits.masked_fill(~positive_mask, torch.finfo(logits.dtype).min), dim=1
    )
    return (denominator - numerator).mean()


def compute_retrieval_metrics(
    student_vectors: torch.Tensor,
    teacher_vectors: torch.Tensor,
    input_vectors: torch.Tensor,
    group_ids: torch.Tensor,
    *,
    temperature: float,
) -> dict[str, float]:
    """Compute pair- and article-level retrieval plus a mean-pooling baseline."""
    student = torch.nn.functional.normalize(student_vectors.float(), dim=-1)
    teacher = torch.nn.functional.normalize(teacher_vectors.float(), dim=-1)
    pooled_input = torch.nn.functional.normalize(input_vectors.float(), dim=-1)
    groups = group_ids.to(dtype=torch.long)
    count = student.shape[0]
    if count == 0:
        raise ValueError("retrieval metrics require at least one example")
    similarities = student @ teacher.T
    input_similarities = pooled_input @ teacher.T
    labels = torch.arange(count)
    positive_articles = groups[:, None].eq(groups[None, :])
    max_k = min(10, count)
    student_top = similarities.topk(max_k, dim=1).indices
    input_top = input_similarities.topk(max_k, dim=1).indices

    metrics = {}
    for k in (1, 5, 10):
        selected_k = min(k, max_k)
        pair_hits = student_top[:, :selected_k].eq(labels[:, None]).any(dim=1)
        article_hits = groups[student_top[:, :selected_k]].eq(groups[:, None]).any(dim=1)
        input_pair_hits = input_top[:, :selected_k].eq(labels[:, None]).any(dim=1)
        input_article_hits = groups[input_top[:, :selected_k]].eq(groups[:, None]).any(dim=1)
        metrics[f"val_retrieval_recall@{k}"] = float(pair_hits.float().mean())
        metrics[f"val_article_retrieval_recall@{k}"] = float(article_hits.float().mean())
        metrics[f"val_input_retrieval_recall@{k}"] = float(input_pair_hits.float().mean())
        metrics[f"val_input_article_retrieval_recall@{k}"] = float(
            input_article_hits.float().mean()
        )

    scaled = similarities / temperature
    scaled_input = input_similarities / temperature
    metrics["val_global_contrastive_loss"] = float(
        0.5 * (
            torch.nn.functional.cross_entropy(scaled, labels)
            + torch.nn.functional.cross_entropy(scaled.T, labels)
        )
    )
    metrics["val_article_contrastive_loss"] = float(
        0.5 * (
            _multi_positive_loss(scaled, positive_articles)
            + _multi_positive_loss(scaled.T, positive_articles.T)
        )
    )
    metrics["val_input_article_contrastive_loss"] = float(
        0.5 * (
            _multi_positive_loss(scaled_input, positive_articles)
            + _multi_positive_loss(scaled_input.T, positive_articles.T)
        )
    )
    metrics["validation_articles"] = int(torch.unique(groups).numel())
    return metrics


# All selection values are computed on the complete validation split. The first
# eight metrics describe semantic/retrieval quality; the remaining three
# describe global contrastive alignment and Fourier-codebook compatibility.
_PREVIEW_SELECTION_METRICS = (
    "val_semantic_cosine",
    "val_coverage_similarity",
    "val_retrieval_recall@1",
    "val_retrieval_recall@5",
    "val_retrieval_recall@10",
    "val_article_retrieval_recall@1",
    "val_article_retrieval_recall@5",
    "val_article_retrieval_recall@10",
)
_FULL_SELECTION_METRICS = (
    *((key, True) for key in _PREVIEW_SELECTION_METRICS),
    ("val_global_contrastive_loss", False),
    ("val_article_contrastive_loss", False),
    ("val_commitment_loss", False),
)


def preview_selection_score(metrics: dict[str, float]) -> float:
    """Unit-balanced proxy for retaining promising intermediate checkpoints."""
    values = [float(metrics[key]) for key in _PREVIEW_SELECTION_METRICS]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("preview selection metrics must be finite")
    return sum(values) / len(values)


def score_full_validation_candidates(
    candidates: list[dict],
) -> list[dict]:
    """Rank checkpoints by pairwise wins across full-validation metrics.

    This avoids mixing cosine, recall, contrastive loss, and PQ commitment
    values with arbitrary scalar weights. Every full-validation metric gets
    one vote; ties get half a vote. Commitment remains in the score, but can
    no longer dominate several downstream quality metrics by its scale.
    """
    if not candidates:
        raise ValueError("at least one checkpoint candidate is required")

    scored = []
    for index, candidate in enumerate(candidates):
        metrics = candidate["metrics"]
        for key, _ in _FULL_SELECTION_METRICS:
            value = float(metrics[key])
            if not math.isfinite(value):
                raise ValueError(f"checkpoint metric {key} must be finite")

        wins = 0.0
        comparisons = 0
        for other_index, other in enumerate(candidates):
            if other_index == index:
                continue
            other_metrics = other["metrics"]
            for key, maximize in _FULL_SELECTION_METRICS:
                value = float(metrics[key])
                other_value = float(other_metrics[key])
                delta = value - other_value
                if abs(delta) <= 1e-12:
                    wins += 0.5
                elif (delta > 0) == maximize:
                    wins += 1.0
                comparisons += 1

        score = wins / comparisons if comparisons else 1.0
        scored.append({**candidate, "selection_score": score})
    return scored


def choose_full_validation_candidate(candidates: list[dict]) -> tuple[dict, list[dict]]:
    """Choose the top-ranked full-validation candidate with deterministic ties."""
    scored = score_full_validation_candidates(candidates)
    selected = max(
        scored,
        key=lambda row: (
            row["selection_score"],
            float(row["metrics"]["val_semantic_cosine"]),
            float(row["metrics"]["val_retrieval_recall@1"]),
            float(row["metrics"]["val_article_retrieval_recall@1"]),
            -float(row["metrics"]["val_commitment_loss"]),
            int(row["global_step"]),
        ),
    )
    return selected, scored



def compute_slot_compression_batch_stats(
    student_slots: torch.Tensor,
    student_mask: torch.Tensor,
    teacher_tokens: torch.Tensor,
    teacher_mask: torch.Tensor,
    pq_indices: torch.Tensor,
    *,
    codebook_size: int,
    source_slots: torch.Tensor,
    source_mask: torch.Tensor,
    source_pq_indices: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Collect per-example slot coverage, diversity, and PQ usage diagnostics.

    Output slot assignment entropy/dead-slot fraction is computed per example
    before aggregation. Source-memory statistics provide a 256-slot baseline,
    so PQ code utilization changes can be attributed to compression only when
    they differ from the original Fourier-encoded input slots.
    """
    if student_slots.ndim != 3 or teacher_tokens.ndim != 3 or source_slots.ndim != 3:
        raise ValueError("slot, source, and teacher vectors must be rank-3 tensors")
    batch, slots, dim = student_slots.shape
    if teacher_tokens.shape != (batch, 2 * slots, dim):
        raise ValueError("teacher context must have shape [B, 2*slots, D]")
    if source_slots.shape != teacher_tokens.shape:
        raise ValueError("source memory must have shape [B, 2*slots, D]")
    if student_mask.shape != (batch, slots):
        raise ValueError("student_mask must match student slots")
    if teacher_mask.shape != teacher_tokens.shape[:2]:
        raise ValueError("teacher_mask must match teacher tokens")
    if source_mask.shape != source_slots.shape[:2]:
        raise ValueError("source_mask must match source slots")
    if pq_indices.ndim != 3 or pq_indices.shape[:2] != (batch, slots):
        raise ValueError("pq_indices must have shape [B, slots, num_subspaces]")
    if source_pq_indices.ndim != 3 or source_pq_indices.shape[:2] != (batch, 2 * slots):
        raise ValueError("source_pq_indices must have shape [B, 2*slots, num_subspaces]")
    if pq_indices.shape[-1] != source_pq_indices.shape[-1]:
        raise ValueError("source and output PQ subspace counts must match")
    if codebook_size < 2:
        raise ValueError("codebook_size must be at least 2")

    student_mask = student_mask.to(device=student_slots.device, dtype=torch.bool)
    teacher_mask = teacher_mask.to(device=teacher_tokens.device, dtype=torch.bool)
    source_mask = source_mask.to(device=source_slots.device, dtype=torch.bool)
    if (
        torch.any(~student_mask.any(dim=1))
        or torch.any(~teacher_mask.any(dim=1))
        or torch.any(~source_mask.any(dim=1))
    ):
        raise ValueError("every example must have valid student, source, and teacher slots")

    student = torch.nn.functional.normalize(student_slots.float(), dim=-1)
    teacher = torch.nn.functional.normalize(teacher_tokens.float(), dim=-1)
    source = torch.nn.functional.normalize(source_slots.float(), dim=-1)

    similarities = torch.bmm(teacher, student.transpose(1, 2))
    similarities = similarities.masked_fill(
        ~student_mask.unsqueeze(1), torch.finfo(similarities.dtype).min
    )
    teacher_best, assignments = similarities.max(dim=-1)
    teacher_best = teacher_best.masked_fill(~teacher_mask, 0.0)

    half = slots
    first_mask = teacher_mask[:, :half]
    second_mask = teacher_mask[:, half:]
    first_best = teacher_best[:, :half]
    second_best = teacher_best[:, half:]

    reverse_similarities = similarities.masked_fill(
        ~teacher_mask.unsqueeze(-1), torch.finfo(similarities.dtype).min
    )
    slot_best = reverse_similarities.max(dim=1).values
    slot_best = slot_best.masked_fill(~student_mask, 0.0)

    slot_similarity = torch.bmm(student, student.transpose(1, 2))
    slot_pairs = (
        student_mask[:, :, None]
        & student_mask[:, None, :]
        & ~torch.eye(slots, device=student.device, dtype=torch.bool)[None]
    )
    slot_similarity = slot_similarity.masked_fill(~slot_pairs, 0.0)

    # Compute usage per example, then aggregate sample-level entropy/effective
    # slot counts. This prevents different examples from hiding each other's
    # dead slots when a single global bincount is used.
    offsets = (
        torch.arange(batch, device=student.device, dtype=torch.long)[:, None] * slots
    )
    flat_assignments = (assignments + offsets).masked_select(teacher_mask)
    assignment_counts_per_example = torch.bincount(
        flat_assignments, minlength=batch * slots
    ).reshape(batch, slots)
    assignment_totals = assignment_counts_per_example.sum(dim=1, keepdim=True).clamp_min(1)
    assignment_probabilities = assignment_counts_per_example.float() / assignment_totals
    assignment_nonzero = assignment_probabilities > 0
    assignment_entropy = -(
        assignment_probabilities
        * assignment_probabilities.clamp_min(1e-12).log()
    ).sum(dim=1)
    normalized_assignment_entropy = assignment_entropy / math.log(max(slots, 2))
    effective_slots_per_example = assignment_entropy.exp()
    dead_fraction_per_example = (
        assignment_counts_per_example == 0
    ).float().mean(dim=1)

    # Measure whether source 256-slot memories already exhibit the same PQ
    # under-utilization or vector redundancy as the compressed memory.
    source_similarities = torch.bmm(teacher, source.transpose(1, 2))
    source_similarities = source_similarities.masked_fill(
        ~source_mask.unsqueeze(1), torch.finfo(source_similarities.dtype).min
    )
    source_teacher_best = source_similarities.max(dim=-1).values.masked_fill(
        ~teacher_mask, 0.0
    )
    source_reverse_similarities = source_similarities.masked_fill(
        ~teacher_mask.unsqueeze(-1), torch.finfo(source_similarities.dtype).min
    )
    source_best = source_reverse_similarities.max(dim=1).values.masked_fill(
        ~source_mask, 0.0
    )

    source_similarity = torch.bmm(source, source.transpose(1, 2))
    source_pairs = (
        source_mask[:, :, None]
        & source_mask[:, None, :]
        & ~torch.eye(2 * slots, device=source.device, dtype=torch.bool)[None]
    )
    source_similarity = source_similarity.masked_fill(~source_pairs, 0.0)

    def code_counts(indices: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        indices = indices.to(device=student.device, dtype=torch.long)
        counts = []
        for subspace in range(indices.shape[-1]):
            selected = indices[:, :, subspace].masked_select(mask)
            if torch.any(selected < 0) or torch.any(selected >= codebook_size):
                raise ValueError("PQ index is outside the configured codebook")
            counts.append(torch.bincount(selected, minlength=codebook_size))
        return torch.stack(counts, dim=0)

    return {
        "teacher_to_slot_sum": teacher_best.sum(),
        "teacher_token_count": teacher_mask.sum(),
        "first_half_sum": first_best.masked_select(first_mask).sum(),
        "first_half_count": first_mask.sum(),
        "second_half_sum": second_best.masked_select(second_mask).sum(),
        "second_half_count": second_mask.sum(),
        "slot_to_teacher_sum": slot_best.sum(),
        "valid_slot_count": student_mask.sum(),
        "slot_pairwise_sum": slot_similarity.sum(),
        "valid_slot_pair_count": slot_pairs.sum(),
        "assignment_counts": assignment_counts_per_example.sum(dim=0),
        "per_example_assignment_entropy_sum": assignment_entropy.sum(),
        "per_example_normalized_assignment_entropy_sum": normalized_assignment_entropy.sum(),
        "per_example_effective_slots_sum": effective_slots_per_example.sum(),
        "per_example_dead_fraction_sum": dead_fraction_per_example.sum(),
        "example_count": torch.tensor(batch, device=student.device),
        "pq_counts": code_counts(pq_indices, student_mask),
        "source_pq_counts": code_counts(source_pq_indices, source_mask),
        "source_teacher_to_slot_sum": source_teacher_best.sum(),
        "source_teacher_token_count": teacher_mask.sum(),
        "source_slot_to_teacher_sum": source_best.sum(),
        "source_valid_slot_count": source_mask.sum(),
        "source_slot_pairwise_sum": source_similarity.sum(),
        "source_valid_slot_pair_count": source_pairs.sum(),
    }

def finalize_slot_compression_metrics(
    totals: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Turn accumulated per-example slot statistics into validation metrics."""
    def ratio(numerator: str, denominator: str) -> float:
        count = int(totals[denominator].item())
        if count == 0:
            return 0.0
        return float((totals[numerator].float() / count).item())

    assignment_counts = totals["assignment_counts"].float()
    assignment_total = assignment_counts.sum()
    if assignment_total > 0:
        probabilities = assignment_counts / assignment_total
        nonzero = probabilities > 0
        global_entropy = -(probabilities[nonzero] * probabilities[nonzero].log()).sum()
        global_effective_slots = global_entropy.exp()
        global_dead_fraction = (assignment_counts == 0).float().mean()
    else:
        global_effective_slots = assignment_total
        global_dead_fraction = assignment_total

    def pq_metrics(count_key: str, prefix: str) -> dict[str, float]:
        counts = totals[count_key].float()
        totals_per_subspace = counts.sum(dim=-1, keepdim=True).clamp_min(1.0)
        probabilities = counts / totals_per_subspace
        entropy = -(
            probabilities
            * probabilities.clamp_min(1e-12).log()
        ).sum(dim=-1)
        perplexity = entropy.exp()
        unique = (counts > 0).sum(dim=-1).float()
        size = counts.shape[-1]
        return {
            f"{prefix}_perplexity_mean": float(perplexity.mean().item()),
            f"{prefix}_utilization_mean": float((unique / size).mean().item()),
        }

    metrics = {
        "val_slot_teacher_to_memory_cosine": ratio(
            "teacher_to_slot_sum", "teacher_token_count"
        ),
        "val_slot_first_half_coverage_cosine": ratio(
            "first_half_sum", "first_half_count"
        ),
        "val_slot_second_half_coverage_cosine": ratio(
            "second_half_sum", "second_half_count"
        ),
        "val_slot_memory_to_teacher_cosine": ratio(
            "slot_to_teacher_sum", "valid_slot_count"
        ),
        "val_slot_mean_pairwise_cosine": ratio(
            "slot_pairwise_sum", "valid_slot_pair_count"
        ),
        "val_slot_source_teacher_to_memory_cosine": ratio(
            "source_teacher_to_slot_sum", "source_teacher_token_count"
        ),
        "val_slot_source_memory_to_teacher_cosine": ratio(
            "source_slot_to_teacher_sum", "source_valid_slot_count"
        ),
        "val_slot_source_mean_pairwise_cosine": ratio(
            "source_slot_pairwise_sum", "source_valid_slot_pair_count"
        ),
        "val_slot_global_effective_count": float(global_effective_slots.item()),
        "val_slot_global_dead_fraction": float(global_dead_fraction.item()),
        "val_slot_assignment_entropy_normalized_per_example": ratio(
            "per_example_normalized_assignment_entropy_sum", "example_count"
        ),
        "val_slot_effective_count_per_example": ratio(
            "per_example_effective_slots_sum", "example_count"
        ),
        "val_slot_dead_fraction_per_example": ratio(
            "per_example_dead_fraction_sum", "example_count"
        ),
    }
    metrics.update(pq_metrics("pq_counts", "val_pq_codebook"))
    metrics.update(pq_metrics("source_pq_counts", "val_source_pq_codebook"))
    return metrics


@torch.no_grad()
def evaluate(
    tokenizer, teacher, merger, loader, *,
    device, pad_token_id, amp_enabled, args,
):
    merger.eval()
    teacher.eval()
    totals = {
        "semantic_cosine": 0.0,
        "coverage_similarity": 0.0,
        "input_mean_cosine": 0.0,
        "commitment_loss": 0.0,
    }
    student_vectors = []
    teacher_vectors = []
    input_vectors = []
    all_group_ids = []
    slot_stats = None
    count = 0
    for batch_index, (left_ids, right_ids, target_ids, group_ids) in enumerate(loader):
        if args.eval_batches and batch_index >= args.eval_batches:
            break
        result = forward_batch(
            tokenizer, teacher, merger, left_ids, right_ids, target_ids,
            pad_token_id=pad_token_id, device=device, amp_enabled=amp_enabled,
            temperature=args.temperature,
            contrastive_weight=args.contrastive_weight,
            coverage_weight=args.coverage_weight,
            commitment_weight=args.commitment_weight,
            group_ids=group_ids,
            negative_bank=None,
            negative_bank_groups=None,
        )
        batch_size = result["student_pooled"].shape[0]
        for key in totals:
            totals[key] += float(result[key].item()) * batch_size
        student_vectors.append(result["student_pooled"].float().cpu())
        teacher_vectors.append(result["teacher_pooled"].float().cpu())
        input_vectors.append(result["input_pooled"].float().cpu())
        all_group_ids.append(group_ids.long().cpu())
        batch_slot_stats = compute_slot_compression_batch_stats(
            result["student_slots"], result["student_slot_mask"],
            result["teacher_tokens"], result["teacher_mask"],
            result["pq_indices"],
            codebook_size=tokenizer.quantizer.codebook_size,
            source_slots=result["source_slots"],
            source_mask=result["source_slot_mask"],
            source_pq_indices=result["source_pq_indices"],
        )
        if slot_stats is None:
            slot_stats = {
                key: value.detach().clone()
                for key, value in batch_slot_stats.items()
            }
        else:
            for key, value in batch_slot_stats.items():
                slot_stats[key] += value.detach()
        count += batch_size

    if count == 0:
        raise RuntimeError("validation split contains no eligible paired examples")

    student = torch.cat(student_vectors)
    target = torch.cat(teacher_vectors)
    pooled_input = torch.cat(input_vectors)
    groups = torch.cat(all_group_ids)
    retrieval = compute_retrieval_metrics(
        student, target, pooled_input, groups, temperature=args.temperature
    )
    slot_metrics = finalize_slot_compression_metrics(slot_stats)
    semantic_cosine = totals["semantic_cosine"] / count
    coverage_similarity = totals["coverage_similarity"] / count
    commitment_loss = totals["commitment_loss"] / count
    # This scalar is retained as a diagnostic view of the weighted losses.
    # best.pt is selected separately by rank aggregation over full-validation
    # semantic, pair/article retrieval, contrastive, and PQ metrics.
    validation_loss = (
        (1.0 - semantic_cosine)
        + args.contrastive_weight * retrieval["val_article_contrastive_loss"]
        + args.coverage_weight * (1.0 - coverage_similarity)
        + args.commitment_weight * commitment_loss
    )
    return {
        "val_loss": validation_loss,
        **{f"val_{key}": value / count for key, value in totals.items()},
        **retrieval,
        **slot_metrics,
        "val_retrieval_accuracy": retrieval["val_retrieval_recall@1"],
        "validation_pairs": count,
    }


def save_checkpoint(
    path, merger, *, step, best_loss, model_config,
    tokenizer_sha256, teacher_sha256, teacher_checkpoint,
    data_metadata, args, selection_metadata=None,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "semantic_embedding_merger_v2",
        "architecture_version": 2,
        "model": {
            key: value.detach().cpu() for key, value in merger.state_dict().items()
        },
        "model_config": model_config,
        "global_step": int(step),
        "best_validation_loss": float(best_loss),
        "tokenizer_checkpoint_sha256": tokenizer_sha256,
        "teacher_checkpoint_sha256": teacher_sha256,
        "teacher_checkpoint": str(teacher_checkpoint),
        "data_metadata": data_metadata,
        "training_args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    if selection_metadata is not None:
        payload["checkpoint_selection"] = selection_metadata
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"sentence metadata not found: {metadata_path}")
    data_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if data_metadata.get("stage") != "merge_sentence_data":
        raise RuntimeError("data-dir is not a prepared Merge sentence dataset")

    device = choose_device(args.device)
    amp_enabled = args.amp == "bf16" and device.type == "cuda"
    if amp_enabled and not torch.cuda.is_bf16_supported():
        raise SystemExit("BF16 was requested but this GPU does not support it")

    tokenizer, tokenizer_config = load_frozen_tokenizer(
        args, data_metadata, device
    )
    tokenizer_sha256 = sha256_file(args.tokenizer_checkpoint)
    teacher_sha256 = sha256_file(args.teacher_checkpoint)
    teacher, teacher_payload = load_teacher(
        args.teacher_checkpoint, tokenizer_sha256=tokenizer_sha256, device=device
    )
    if teacher.config.context_length != 2 * tokenizer_config.context_length:
        raise RuntimeError("teacher context length must equal twice tokenizer context")
    if teacher.config.embed_dim != tokenizer_config.embed_dim:
        raise RuntimeError("teacher and tokenizer embedding dimensions differ")

    train_data = ArticleAwarePairDataset(
        args.data_dir, "train", context_length=tokenizer_config.context_length
    )
    validation_data = ArticleAwarePairDataset(
        args.data_dir, "validation", context_length=tokenizer_config.context_length
    )
    collate = lambda rows: collate_semantic_sentence_pairs(
        rows, pad_token_id=tokenizer_config.pad_token_id,
        context_length=tokenizer_config.context_length,
    )
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, drop_last=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        collate_fn=collate,
    )
    validation_loader = DataLoader(
        validation_data, batch_size=args.batch_size, shuffle=False, drop_last=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        collate_fn=collate,
    )
    print(
        f"[SEM v2] train_pairs={len(train_data):,} "
        f"validation_pairs={len(validation_data):,} "
        f"train_articles={len(set(train_data.group_ids)):,} "
        f"validation_articles={len(set(validation_data.group_ids)):,} "
        f"input={tokenizer_config.context_length}+{tokenizer_config.context_length} "
        f"output={tokenizer_config.context_length} dim={tokenizer_config.embed_dim}"
    )
    print(
        f"[SEM v2] contextual teacher: layers={teacher.config.num_layers} "
        f"context={teacher.config.context_length} "
        f"trained_step={teacher_payload.get('global_step')}"
    )

    model_config = {
        "embed_dim": tokenizer_config.embed_dim,
        "slots": tokenizer_config.context_length,
        "input_layers": args.input_layers,
        "perceiver_layers": args.perceiver_layers,
        "num_heads": args.num_heads,
        "ffn_multiplier": args.ffn_multiplier,
        "dropout": args.dropout,
    }
    merger = build_model(tokenizer_config, args).to(device)

    if args.eval_only:
        checkpoint_paths = [args.checkpoint, *args.compare_checkpoint]
        unique_paths = []
        seen_paths = set()
        for path in checkpoint_paths:
            key = str(path.expanduser())
            if key not in seen_paths:
                unique_paths.append(path)
                seen_paths.add(key)

        if args.compare_checkpoint:
            # Candidate comparison must always use the full validation split,
            # even if --eval-batches was supplied for ordinary quick checks.
            selection_args = argparse.Namespace(**vars(args))
            selection_args.eval_batches = 0
            candidates = []
            for checkpoint_path in unique_paths:
                checkpoint = torch.load(
                    checkpoint_path, map_location="cpu", weights_only=True
                )
                if checkpoint.get("stage") != "semantic_embedding_merger_v2":
                    raise RuntimeError(
                        f"{checkpoint_path} is not a SEM v2 checkpoint"
                    )
                if checkpoint.get("tokenizer_checkpoint_sha256") != tokenizer_sha256:
                    raise RuntimeError(
                        f"{checkpoint_path} uses a different tokenizer checkpoint"
                    )
                if checkpoint.get("teacher_checkpoint_sha256") != teacher_sha256:
                    raise RuntimeError(
                        f"{checkpoint_path} uses a different teacher checkpoint"
                    )
                candidate_merger = SemanticEmbeddingMerger(
                    **checkpoint["model_config"]
                ).to(device)
                candidate_merger.load_state_dict(checkpoint["model"], strict=True)
                candidate_metrics = evaluate(
                    tokenizer, teacher, candidate_merger, validation_loader,
                    device=device, pad_token_id=tokenizer_config.pad_token_id,
                    amp_enabled=amp_enabled, args=selection_args,
                )
                candidates.append({
                    "checkpoint": str(checkpoint_path),
                    "global_step": int(checkpoint["global_step"]),
                    "metrics": candidate_metrics,
                })

            selected, scored_candidates = choose_full_validation_candidate(candidates)
            saved_path = None
            if args.save_selected_checkpoint is not None:
                saved_path = args.save_selected_checkpoint
                if saved_path.exists():
                    raise FileExistsError(
                        f"refusing to overwrite selected checkpoint: {saved_path}"
                    )
                saved_path.parent.mkdir(parents=True, exist_ok=True)
                selected_payload = torch.load(
                    selected["checkpoint"], map_location="cpu", weights_only=True
                )
                selected_payload["checkpoint_selection_score"] = float(
                    selected["selection_score"]
                )
                selected_payload["full_validation_metrics"] = selected["metrics"]
                temporary = saved_path.with_suffix(saved_path.suffix + ".tmp")
                torch.save(selected_payload, temporary)
                temporary.replace(saved_path)

            print(json.dumps({
                "event": "sem_v2_checkpoint_comparison",
                "selection_policy": "pairwise rank aggregation over 11 full-validation metrics",
                "selected_checkpoint": selected["checkpoint"],
                "selected_step": selected["global_step"],
                "selection_score": selected["selection_score"],
                "saved_selected_checkpoint": str(saved_path) if saved_path else None,
                "candidates": scored_candidates,
            }, ensure_ascii=False, indent=2))
            return 0

        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint.get("stage") != "semantic_embedding_merger_v2":
            raise RuntimeError("checkpoint is not a SEM v2 checkpoint")
        if checkpoint.get("tokenizer_checkpoint_sha256") != tokenizer_sha256:
            raise RuntimeError("SEM checkpoint uses a different tokenizer checkpoint")
        if checkpoint.get("teacher_checkpoint_sha256") != teacher_sha256:
            raise RuntimeError("SEM checkpoint uses a different teacher checkpoint")
        merger = SemanticEmbeddingMerger(**checkpoint["model_config"]).to(device)
        merger.load_state_dict(checkpoint["model"], strict=True)
        metrics = evaluate(
            tokenizer, teacher, merger, validation_loader,
            device=device, pad_token_id=tokenizer_config.pad_token_id,
            amp_enabled=amp_enabled, args=args,
        )
        print(json.dumps({
            "event": "sem_v2_evaluation",
            "checkpoint": str(args.checkpoint),
            "device": str(device),
            "amp_bf16": amp_enabled,
            "metrics": metrics,
        }, ensure_ascii=False, indent=2))
        return 0

    args.run_dir.mkdir(parents=True, exist_ok=True)
    if any(args.run_dir.iterdir()):
        raise SystemExit(f"run directory is not empty: {args.run_dir}")
    run_config = {
        "stage": "semantic_embedding_merger_v2",
        "model": model_config,
        "teacher_checkpoint": str(args.teacher_checkpoint),
        "teacher_checkpoint_sha256": teacher_sha256,
        "tokenizer_checkpoint": str(args.tokenizer_checkpoint),
        "tokenizer_checkpoint_sha256": tokenizer_sha256,
        "data_metadata": data_metadata,
        "training_args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    (args.run_dir / "config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    optimizer = torch.optim.AdamW(
        merger.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    def lr_lambda(step):
        if args.warmup_steps and step < args.warmup_steps:
            return float(step + 1) / float(args.warmup_steps)
        progress = (step - args.warmup_steps) / max(args.steps - args.warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        ratio = args.min_learning_rate / args.learning_rate
        return ratio + (1.0 - ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    queue = TeacherNegativeQueue(args.contrastive_queue_size, device)
    train_iter = iter(train_loader)
    metrics_path = args.run_dir / "metrics.jsonl"
    preview_best_loss = float("inf")
    preview_candidates = []
    merger.train()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(args.grad_accum_steps):
            try:
                left_ids, right_ids, target_ids, group_ids = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                left_ids, right_ids, target_ids, group_ids = next(train_iter)
            negative_bank, negative_bank_groups = queue.bank()
            result = forward_batch(
                tokenizer, teacher, merger, left_ids, right_ids, target_ids,
                pad_token_id=tokenizer_config.pad_token_id,
                device=device, amp_enabled=amp_enabled,
                temperature=args.temperature,
                contrastive_weight=args.contrastive_weight,
                coverage_weight=args.coverage_weight,
                commitment_weight=args.commitment_weight,
                group_ids=group_ids,
                negative_bank=negative_bank,
                negative_bank_groups=negative_bank_groups,
            )
            (result["loss"] / args.grad_accum_steps).backward()
            queue.enqueue(result["teacher_pooled"], group_ids)
            loss_sum += float(result["loss"].detach().item())

        grad_norm = torch.nn.utils.clip_grad_norm_(
            merger.parameters(), args.max_grad_norm
        )
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 25 == 0:
            queue_size = queue.values.shape[0] if queue.values.numel() else 0
            print(
                f"[SEM v2] step={step} loss={loss_sum / args.grad_accum_steps:.6f} "
                f"queue={queue_size} grad_norm={float(grad_norm):.3f} "
                f"lr={scheduler.get_last_lr()[0]:.3e}"
            )

        if step % args.eval_steps == 0 or step == args.steps:
            metrics = evaluate(
                tokenizer, teacher, merger, validation_loader,
                device=device, pad_token_id=tokenizer_config.pad_token_id,
                amp_enabled=amp_enabled, args=args,
            )
            validation_loss = float(metrics["val_loss"])
            preview_best_loss = min(preview_best_loss, validation_loss)
            preview_score = preview_selection_score(metrics)
            record = {
                "event": "validation",
                "global_step": step,
                "preview_selection_score": preview_score,
                "metrics": metrics,
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps(record, ensure_ascii=False))

            candidate_path = (
                args.run_dir / "checkpoints" / f"selection_candidate_{step:06d}.pt"
            )
            preview_candidates.append({
                "preview_score": preview_score,
                "global_step": step,
                "path": candidate_path,
            })
            preview_candidates.sort(
                key=lambda row: (row["preview_score"], row["global_step"]),
                reverse=True,
            )
            retained_candidates = preview_candidates[:3]
            retained_paths = {row["path"] for row in retained_candidates}
            for discarded in preview_candidates[3:]:
                if discarded["path"].exists():
                    discarded["path"].unlink()
            preview_candidates = retained_candidates
            if candidate_path in retained_paths:
                save_checkpoint(
                    candidate_path, merger,
                    step=step, best_loss=preview_best_loss, model_config=model_config,
                    tokenizer_sha256=tokenizer_sha256,
                    teacher_sha256=teacher_sha256,
                    teacher_checkpoint=args.teacher_checkpoint,
                    data_metadata=data_metadata, args=args,
                )
            save_checkpoint(
                args.run_dir / "checkpoints" / "latest.pt", merger,
                step=step, best_loss=preview_best_loss, model_config=model_config,
                tokenizer_sha256=tokenizer_sha256,
                teacher_sha256=teacher_sha256,
                teacher_checkpoint=args.teacher_checkpoint,
                data_metadata=data_metadata, args=args,
            )
            merger.train()

    # Re-score the top three preview candidates and the final checkpoint on
    # the complete validation set. The preview subset only narrows the shortlist;
    # final selection uses a unit-balanced rank aggregation over full metrics.
    selection_args = argparse.Namespace(**vars(args))
    selection_args.eval_batches = 0
    candidate_paths = [
        row["path"] for row in preview_candidates
    ] + [args.run_dir / "checkpoints" / "latest.pt"]
    full_results = []
    seen_steps = set()
    for candidate_path in candidate_paths:
        checkpoint = torch.load(candidate_path, map_location="cpu", weights_only=True)
        candidate_step = int(checkpoint["global_step"])
        if candidate_step in seen_steps:
            continue
        seen_steps.add(candidate_step)
        merger.load_state_dict(checkpoint["model"], strict=True)
        full_metrics = evaluate(
            tokenizer, teacher, merger, validation_loader,
            device=device, pad_token_id=tokenizer_config.pad_token_id,
            amp_enabled=amp_enabled, args=selection_args,
        )
        full_results.append({
            "checkpoint": str(candidate_path),
            "global_step": candidate_step,
            "metrics": full_metrics,
        })
    selected, scored_full_results = choose_full_validation_candidate(full_results)
    selected_checkpoint = torch.load(
        selected["checkpoint"], map_location="cpu", weights_only=True
    )
    merger.load_state_dict(selected_checkpoint["model"], strict=True)
    save_checkpoint(
        args.run_dir / "checkpoints" / "best.pt", merger,
        step=selected["global_step"],
        best_loss=selected["metrics"]["val_loss"],
        model_config=selected_checkpoint["model_config"],
        tokenizer_sha256=tokenizer_sha256,
        teacher_sha256=teacher_sha256,
        teacher_checkpoint=args.teacher_checkpoint,
        data_metadata=data_metadata, args=args,
        selection_metadata={
            "policy": "pairwise rank aggregation over 11 full-validation metrics",
            "score": float(selected["selection_score"]),
            "metrics": selected["metrics"],
        },
    )
    selection_record = {
        "event": "full_validation_checkpoint_selection",
        "selection_policy": "pairwise rank aggregation over 11 full-validation metrics",
        "selected_checkpoint": "best.pt",
        "selected_step": selected["global_step"],
        "selected_selection_score": selected["selection_score"],
        "candidates": scored_full_results,
    }
    with metrics_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(selection_record, ensure_ascii=False) + "\n")
    print(json.dumps(selection_record, ensure_ascii=False, indent=2))
    print(f"completed SEM v2 training: {args.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
