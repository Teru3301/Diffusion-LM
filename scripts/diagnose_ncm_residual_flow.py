#!/usr/bin/env python3
"""Measure per-level residual flow in an NCM multiscale residual VQ tokenizer.

The diagnostic replays the quantizer's eval-time assignments without calling
its forward method, so EMA buffers are never updated. All corpus-level geometry
is accumulated over the selected split; covariance/effective-rank estimates use
a deterministic, evenly spaced sample capped per level.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdlm.ncm_tokenizer import NCMTokenizer, NCMTokenizerConfig
from scripts.train_ncm_tokenizer import TokenChunkDataset, choose_device


@dataclass
class LevelBatch:
    """One level's tensors needed to aggregate residual-flow measurements."""

    residual_before: torch.Tensor
    level_input: torch.Tensor
    quantized: torch.Tensor
    quantization_error: torch.Tensor
    indices: torch.Tensor
    level_valid: torch.Tensor
    valid_fraction: torch.Tensor
    contribution: torch.Tensor
    residual_after: torch.Tensor
    invariant_error: torch.Tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        required=True,
        help="Checkpoint to inspect; repeat the flag to compare multiple checkpoints.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/ncm-wikipedia-ru"))
    parser.add_argument(
        "--split", choices=("train", "validation"), default="validation"
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="Maximum number of batches; 0 processes the complete split.",
    )
    parser.add_argument(
        "--rank-samples",
        type=int,
        default=8192,
        help="Maximum deterministic input vectors per level for covariance/rank.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory; by default each JSON is saved beside its checkpoint.",
    )
    args = parser.parse_args()
    if args.batch_size <= 0 or args.num_workers < 0 or args.max_batches < 0:
        parser.error("--batch-size must be positive; worker/batch limits non-negative")
    if args.rank_samples <= 0:
        parser.error("--rank-samples must be positive")
    return args


def _valid_fraction(valid_mask: torch.Tensor, target_length: int) -> torch.Tensor:
    """Match the area-resized validity fractions used by the quantizer."""
    if valid_mask.shape[1] == target_length:
        return valid_mask.float()
    return F.interpolate(
        valid_mask.float().unsqueeze(1),
        size=target_length,
        mode="area",
    ).squeeze(1)


@torch.inference_mode()
def collect_level_measurements(
    quantizer: Any,
    features: torch.Tensor,
    attention_mask: torch.Tensor,
) -> list[LevelBatch]:
    """Replay coarse-to-fine quantization and retain the actual Phi contribution.

    This mirrors MultiscaleResidualVectorQuantizer.forward in eval mode:
    area-downsample the current residual, assign nearest codes, mask invalid
    coarse cells, apply the level's ResidualPhi/upsampling, then subtract that
    contribution. No codebook forward calls are made, so EMA state is untouched.
    """
    if features.ndim != 3:
        raise ValueError("features must have shape [batch, context_length, embed_dim]")
    if attention_mask.shape != features.shape[:2]:
        raise ValueError("attention_mask must match features [batch, context_length]")

    residual = features.detach().float().clone()
    cumulative = torch.zeros_like(residual)
    measurements: list[LevelBatch] = []

    for level_index, level_length in enumerate(quantizer.levels):
        residual_before = residual
        level_input = quantizer._downsample(residual_before, level_length)
        valid_fraction = _valid_fraction(attention_mask, level_length)
        level_valid = valid_fraction > 0

        book = quantizer.codebooks[level_index]
        flat = level_input.reshape(-1, quantizer.embed_dim)
        indices = book._distances(flat).argmin(dim=-1).view(
            features.shape[0], level_length
        )
        quantized = F.embedding(indices, book.embedding).to(level_input.dtype)
        quantized = quantized.masked_fill(~level_valid.unsqueeze(-1), 0.0)

        contribution = quantizer._level_contribution(
            quantized,
            level_index,
            valid_mask=attention_mask,
        )
        residual_after = residual_before - contribution
        cumulative = cumulative + contribution
        invariant_error = residual_after - (features.float() - cumulative)

        measurements.append(
            LevelBatch(
                residual_before=residual_before,
                level_input=level_input,
                quantized=quantized,
                quantization_error=level_input - quantized,
                indices=indices,
                level_valid=level_valid,
                valid_fraction=valid_fraction,
                contribution=contribution,
                residual_after=residual_after,
                invariant_error=invariant_error,
            )
        )
        residual = residual_after

    return measurements


def _effective_rank(
    vector_sum: torch.Tensor,
    cross_sum: torch.Tensor,
    sample_count: int,
) -> dict[str, float]:
    if sample_count <= 1:
        return {
            "effective_rank": 0.0,
            "top_eigenvalue_share": 0.0,
            "mean_vector_rms": 0.0,
            "centered_rms": 0.0,
        }

    mean = vector_sum / sample_count
    covariance = cross_sum / sample_count - torch.outer(mean, mean)
    covariance = (covariance + covariance.t()) * 0.5
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0.0)
    total = eigenvalues.sum()
    if not torch.isfinite(total) or float(total.item()) <= 1e-12:
        rank = 0.0
        top_share = 0.0
        centered_rms = 0.0
    else:
        probabilities = eigenvalues / total
        nonzero = probabilities > 0
        rank = float(
            torch.exp(
                -(probabilities[nonzero] * probabilities[nonzero].log()).sum()
            ).item()
        )
        top_share = float(probabilities.max().item())
        centered_rms = float((total / eigenvalues.numel()).sqrt().item())

    return {
        "effective_rank": rank,
        "top_eigenvalue_share": top_share,
        "mean_vector_rms": float(mean.square().mean().sqrt().item()),
        "centered_rms": centered_rms,
    }


class MetricAccumulator:
    """Streaming sufficient statistics for one level and one sequence group."""

    def __init__(
        self,
        embed_dim: int,
        codebook_size: int,
        rank_samples: int,
        *,
        collect_codes: bool,
        collect_rank: bool,
        rank_samples_per_batch: int | None = None,
    ) -> None:
        self.embed_dim = embed_dim
        self.rank_samples_limit = rank_samples
        self.rank_samples_per_batch = rank_samples_per_batch or rank_samples
        self.collect_codes = collect_codes
        self.collect_rank = collect_rank

        self.sequence_count = 0
        self.valid_tokens = 0
        self.coarse_positions = 0
        self.partial_coarse_positions = 0

        self.residual_before_sq = 0.0
        self.residual_after_sq = 0.0
        self.contribution_sq = 0.0
        self.residual_contribution_dot = 0.0
        self.level_input_sq = 0.0
        self.quantized_sq = 0.0
        self.quantization_error_sq = 0.0
        self.valid_fraction_sum = 0.0
        self.invariant_max_abs = 0.0

        self.code_counts = (
            torch.zeros(codebook_size, dtype=torch.long)
            if collect_codes
            else None
        )
        self.rank_count = 0
        self.rank_sum = torch.zeros(embed_dim, dtype=torch.float64)
        self.rank_cross_sum = torch.zeros(embed_dim, embed_dim, dtype=torch.float64)

    def update(
        self,
        measurement: LevelBatch,
        attention_mask: torch.Tensor,
        row_selector: torch.Tensor,
    ) -> None:
        if not bool(row_selector.any()):
            return

        mask = attention_mask[row_selector].bool()
        residual_before = measurement.residual_before[row_selector]
        residual_after = measurement.residual_after[row_selector]
        contribution = measurement.contribution[row_selector]
        invariant_error = measurement.invariant_error[row_selector]
        level_input = measurement.level_input[row_selector]
        quantized = measurement.quantized[row_selector]
        quantization_error = measurement.quantization_error[row_selector]
        indices = measurement.indices[row_selector]
        level_valid = measurement.level_valid[row_selector]
        valid_fraction = measurement.valid_fraction[row_selector]

        self.sequence_count += int(mask.any(dim=1).sum().item())
        self.valid_tokens += int(mask.sum().item())

        before_vectors = residual_before[mask].float()
        after_vectors = residual_after[mask].float()
        contribution_vectors = contribution[mask].float()
        if before_vectors.numel():
            self.residual_before_sq += float(before_vectors.square().sum().item())
            self.residual_after_sq += float(after_vectors.square().sum().item())
            self.contribution_sq += float(contribution_vectors.square().sum().item())
            self.residual_contribution_dot += float(
                (before_vectors * contribution_vectors).sum().item()
            )
            self.invariant_max_abs = max(
                self.invariant_max_abs,
                float(invariant_error[mask].abs().max().item()),
            )

        input_vectors = level_input[level_valid].float()
        quantized_vectors = quantized[level_valid].float()
        error_vectors = quantization_error[level_valid].float()
        coarse_count = int(level_valid.sum().item())
        self.coarse_positions += coarse_count
        if coarse_count:
            self.level_input_sq += float(input_vectors.square().sum().item())
            self.quantized_sq += float(quantized_vectors.square().sum().item())
            self.quantization_error_sq += float(error_vectors.square().sum().item())
            fractions = valid_fraction[level_valid]
            self.valid_fraction_sum += float(fractions.sum().item())
            self.partial_coarse_positions += int(
                ((fractions > 0) & (fractions < 1)).sum().item()
            )

        if self.code_counts is not None and coarse_count:
            self.code_counts += torch.bincount(
                indices[level_valid].detach().cpu(),
                minlength=self.code_counts.numel(),
            )

        if self.collect_rank and coarse_count and self.rank_count < self.rank_samples_limit:
            take = min(
                self.rank_samples_limit - self.rank_count,
                self.rank_samples_per_batch,
                coarse_count,
            )
            # Evenly spaced positions make the bounded covariance sample
            # deterministic and spread it across each batch's valid vectors.
            positions = torch.linspace(
                0,
                coarse_count - 1,
                steps=take,
                device=input_vectors.device,
            ).round().long()
            sample = input_vectors.index_select(0, positions).double().cpu()
            self.rank_sum += sample.sum(dim=0)
            self.rank_cross_sum += sample.t() @ sample
            self.rank_count += int(sample.shape[0])

    @staticmethod
    def _rms(square_sum: float, count: int) -> float | None:
        if count <= 0:
            return None
        return math.sqrt(max(square_sum, 0.0) / count)

    def to_dict(self) -> dict[str, Any]:
        valid_values = self.valid_tokens * self.embed_dim
        coarse_values = self.coarse_positions * self.embed_dim
        before_norm = math.sqrt(max(self.residual_before_sq, 0.0))
        contribution_norm = math.sqrt(max(self.contribution_sq, 0.0))
        cosine_denominator = before_norm * contribution_norm

        if self.residual_before_sq > 0:
            energy_ratio = self.residual_after_sq / self.residual_before_sq
            norm_ratio = contribution_norm / before_norm
        else:
            energy_ratio = None
            norm_ratio = None
        cosine = (
            self.residual_contribution_dot / cosine_denominator
            if cosine_denominator > 0
            else None
        )

        result: dict[str, Any] = {
            "sequences": self.sequence_count,
            "valid_tokens": self.valid_tokens,
            "coarse_valid_positions": self.coarse_positions,
            "residual_before_rms": self._rms(
                self.residual_before_sq, valid_values
            ),
            "contribution_rms": self._rms(self.contribution_sq, valid_values),
            "residual_after_rms": self._rms(self.residual_after_sq, valid_values),
            "contribution_to_residual_norm_ratio": norm_ratio,
            "residual_contribution_cosine": cosine,
            "residual_energy_after_over_before": energy_ratio,
            "residual_energy_reduction_fraction": (
                1.0 - energy_ratio if energy_ratio is not None else None
            ),
            "downsampled_residual_rms": self._rms(
                self.level_input_sq, coarse_values
            ),
            "nearest_code_vector_rms": self._rms(
                self.quantized_sq, coarse_values
            ),
            "nearest_code_error_rms": self._rms(
                self.quantization_error_sq, coarse_values
            ),
            "mean_valid_fraction_of_coarse_cells": (
                self.valid_fraction_sum / self.coarse_positions
                if self.coarse_positions
                else None
            ),
            "partial_coarse_cell_fraction": (
                self.partial_coarse_positions / self.coarse_positions
                if self.coarse_positions
                else None
            ),
            "residual_reconstruction_invariant_max_abs": self.invariant_max_abs,
        }

        if self.collect_codes and self.code_counts is not None:
            total = int(self.code_counts.sum().item())
            probabilities = self.code_counts.double() / max(total, 1)
            nonzero = probabilities > 0
            perplexity = (
                float(
                    torch.exp(
                        -(probabilities[nonzero] * probabilities[nonzero].log()).sum()
                    ).item()
                )
                if bool(nonzero.any())
                else 0.0
            )
            top_count = max(1, math.ceil(self.code_counts.numel() * 0.01))
            sorted_probabilities = probabilities.sort(descending=True).values
            result["code_usage"] = {
                "assignments": total,
                "used": int((self.code_counts > 0).sum().item()),
                "codebook_size": int(self.code_counts.numel()),
                "perplexity": perplexity,
                "effective_utilization": perplexity / max(1, self.code_counts.numel()),
                "max_code_share": (
                    float(probabilities.max().item()) if total else 0.0
                ),
                "top_10_code_share": float(sorted_probabilities[:10].sum().item()),
                "top_1_percent_code_share": float(
                    sorted_probabilities[:top_count].sum().item()
                ),
            }

        if self.collect_rank:
            rank_stats = _effective_rank(
                self.rank_sum, self.rank_cross_sum, self.rank_count
            )
            rank_stats["sample_count"] = self.rank_count
            rank_stats["sample_limit"] = self.rank_samples_limit
            rank_stats["sample_per_batch_limit"] = self.rank_samples_per_batch
            result["downsampled_input_geometry"] = rank_stats

        return result


def _length_buckets(context_length: int) -> list[tuple[str, int, int]]:
    """Four approximately equal valid-length buckets, inclusive bounds."""
    first = context_length // 4
    second = context_length // 2
    third = (3 * context_length) // 4
    bounds = [
        (1, max(1, first)),
        (max(1, first + 1), max(1, second)),
        (max(1, second + 1), max(1, third)),
        (max(1, third + 1), context_length),
    ]
    return [
        (f"tokens_{lower:03d}_{upper:03d}", lower, upper)
        for lower, upper in bounds
    ]


def _codebook_geometry(book: Any) -> dict[str, float]:
    embedding = book.embedding.detach().float().cpu()
    mean = embedding.mean(dim=0)
    centered = embedding - mean
    covariance = centered.t() @ centered / max(1, embedding.shape[0])
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0.0)
    total = eigenvalues.sum()
    if float(total.item()) > 1e-12:
        probabilities = eigenvalues / total
        nonzero = probabilities > 0
        effective_rank = float(
            torch.exp(
                -(probabilities[nonzero] * probabilities[nonzero].log()).sum()
            ).item()
        )
        top_share = float(probabilities.max().item())
    else:
        effective_rank = 0.0
        top_share = 0.0
    return {
        "embedding_rms": float(embedding.square().mean().sqrt().item()),
        "embedding_centered_rms": float(centered.square().mean().sqrt().item()),
        "effective_rank": effective_rank,
        "top_eigenvalue_share": top_share,
    }


@torch.inference_mode()
def analyze_model(
    model: NCMTokenizer,
    loader: DataLoader,
    device: torch.device,
    *,
    max_batches: int = 0,
    rank_samples: int = 8192,
) -> dict[str, Any]:
    """Aggregate residual flow over a deterministic loader."""
    model.eval()
    config = model.config
    levels = config.levels
    bucket_defs = _length_buckets(config.context_length)
    loader_batches = len(loader)
    evaluated_batches = (
        min(max_batches, loader_batches) if max_batches else loader_batches
    )
    rank_samples_per_batch = max(
        1, math.ceil(rank_samples / max(1, evaluated_batches))
    )

    global_accumulators = [
        MetricAccumulator(
            config.embed_dim,
            book.codebook_size,
            rank_samples,
            collect_codes=True,
            collect_rank=True,
            rank_samples_per_batch=rank_samples_per_batch,
        )
        for book in model.quantizer.codebooks
    ]
    bucket_accumulators = {
        label: [
            MetricAccumulator(
                config.embed_dim,
                book.codebook_size,
                rank_samples=1,
                collect_codes=False,
                collect_rank=False,
            )
            for book in model.quantizer.codebooks
        ]
        for label, _, _ in bucket_defs
    }

    feature_sq_sum = 0.0
    feature_value_count = 0
    within_sequence_std_sum = 0.0
    within_sequence_std_count = 0
    batches_seen = 0
    sequences_seen = 0
    valid_tokens_seen = 0

    for batch_index, input_ids in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = input_ids.ne(config.pad_token_id)
        features = model.encoder(input_ids, ~attention_mask).float()

        valid_features = features[attention_mask]
        if valid_features.numel():
            feature_sq_sum += float(valid_features.square().sum().item())
            feature_value_count += valid_features.numel()
        for row in range(features.shape[0]):
            row_features = features[row, attention_mask[row]]
            if row_features.shape[0] > 1:
                within_sequence_std_sum += float(
                    row_features.std(dim=0).mean().item()
                )
                within_sequence_std_count += 1

        measurements = collect_level_measurements(
            model.quantizer, features, attention_mask
        )
        all_rows = torch.ones(
            input_ids.shape[0], device=device, dtype=torch.bool
        )
        lengths = attention_mask.sum(dim=1)

        for level_index, measurement in enumerate(measurements):
            global_accumulators[level_index].update(
                measurement, attention_mask, all_rows
            )
            for label, lower, upper in bucket_defs:
                selector = (lengths >= lower) & (lengths <= upper)
                if bool(selector.any()):
                    bucket_accumulators[label][level_index].update(
                        measurement, attention_mask, selector
                    )

        batch_sequences = int(attention_mask.any(dim=1).sum().item())
        batch_tokens = int(attention_mask.sum().item())
        sequences_seen += batch_sequences
        valid_tokens_seen += batch_tokens
        batches_seen += 1

        if batches_seen % 100 == 0:
            print(
                f"processed {sequences_seen:,} sequences "
                f"({valid_tokens_seen:,} valid tokens)"
            )

    if batches_seen == 0 or valid_tokens_seen == 0:
        raise RuntimeError("The selected split yielded no non-padding tokens")

    per_level: list[dict[str, Any]] = []
    for index, (level_length, book, accumulator) in enumerate(
        zip(levels, model.quantizer.codebooks, global_accumulators), 1
    ):
        per_level.append(
            {
                "level": index,
                "level_length": level_length,
                "global": accumulator.to_dict(),
                "length_buckets": {
                    label: bucket_accumulators[label][index - 1].to_dict()
                    for label, _, _ in bucket_defs
                },
                "codebook_geometry": _codebook_geometry(book),
            }
        )

    result = {
        "event": "ncm_residual_flow_diagnostics",
        "global_step": None,
        "split": None,
        "device": str(device),
        "amp": False,
        "precision": "FP32 geometric replay",
        "batches_evaluated": batches_seen,
        "sequences_evaluated": sequences_seen,
        "valid_tokens_evaluated": valid_tokens_seen,
        "encoder_features": {
            "rms": math.sqrt(feature_sq_sum / max(1, feature_value_count)),
            "mean_within_sequence_feature_std": (
                within_sequence_std_sum / within_sequence_std_count
                if within_sequence_std_count
                else None
            ),
        },
        "length_buckets": [
            {"name": label, "min_valid_tokens": lower, "max_valid_tokens": upper}
            for label, lower, upper in bucket_defs
        ],
        "rank_estimation": (
            "Effective rank uses a deterministic evenly spaced sample across the "
            "processed batches, capped at "
            f"{rank_samples:,} downsampled residual vectors per level. All other "
            "reported residual, code usage, and valid-fraction statistics use "
            "every evaluated validation token/assignment."
        ),
        "levels": per_level,
    }
    return result


def _validate_metadata(
    metadata: dict[str, Any], config: NCMTokenizerConfig, split_path: Path
) -> None:
    if int(metadata["sequence_length"]) != config.context_length:
        raise SystemExit(
            "Dataset sequence_length does not match checkpoint context_length"
        )
    if int(metadata["vocab_size"]) != config.vocab_size:
        raise SystemExit("Dataset vocabulary does not match checkpoint")
    pad_id = int(metadata["token_ids"]["[PAD]"])
    if pad_id != config.pad_token_id:
        raise SystemExit("Dataset PAD ID does not match checkpoint")
    if not split_path.is_file():
        raise SystemExit(f"Required dataset split not found: {split_path}")


def analyze_checkpoint(args: argparse.Namespace, checkpoint_path: Path) -> Path:
    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")

    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise SystemExit(f"Required dataset metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    split_path = args.data_dir / f"{args.split}.bin"

    device = choose_device(args.device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = NCMTokenizerConfig.from_dict(checkpoint["config"])
    _validate_metadata(metadata, config, split_path)

    model = NCMTokenizer(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    dataset = TokenChunkDataset(split_path, config.context_length)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    print(
        f"\ncheckpoint={checkpoint_path} "
        f"step={checkpoint.get('global_step', -1)} "
        f"split={args.split} sequences={len(dataset):,} device={device}"
    )

    result = analyze_model(
        model,
        loader,
        device,
        max_batches=args.max_batches,
        rank_samples=args.rank_samples,
    )
    result["checkpoint"] = str(checkpoint_path)
    result["global_step"] = int(checkpoint.get("global_step", -1))
    result["split"] = args.split
    result["model_config"] = {
        "context_length": config.context_length,
        "embed_dim": config.embed_dim,
        "levels": list(config.levels),
        "codebook_sizes": list(config.codebook_sizes),
        "quant_resi_ratio": config.quant_resi_ratio,
        "pad_token_id": config.pad_token_id,
    }

    output_dir = args.output_dir or checkpoint_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / (
        f"{checkpoint_path.stem}-residual-flow-{args.split}.json"
    )
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _print_summary(result)
    print(f"Saved: {output_path}")
    return output_path


def _print_summary(result: dict[str, Any]) -> None:
    print("\nPer-level residual flow")
    print(
        "level len  tokens  input_RMS  residual_RMS  delta_RMS  "
        "cos(R,d)  |d|/|R|  energy_gain  ppl    used"
    )
    for item in result["levels"]:
        metrics = item["global"]
        usage = metrics.get("code_usage", {})
        def fmt(value: Any, width: int = 9) -> str:
            return f"{value:{width}.4f}" if value is not None else f"{'n/a':>{width}}"
        print(
            f"L{item['level']:02d} "
            f"{item['level_length']:>3d} "
            f"{metrics['valid_tokens']:>7d} "
            f"{fmt(metrics['downsampled_residual_rms'])} "
            f"{fmt(metrics['residual_before_rms'])} "
            f"{fmt(metrics['contribution_rms'])} "
            f"{fmt(metrics['residual_contribution_cosine'])} "
            f"{fmt(metrics['contribution_to_residual_norm_ratio'])} "
            f"{fmt(metrics['residual_energy_reduction_fraction'])} "
            f"{fmt(usage.get('perplexity'), 7)} "
            f"{usage.get('used', 0):>4d}"
        )

    print("\nLength-bucket residual energy reduction")
    labels = [bucket["name"] for bucket in result["length_buckets"]]
    print("level " + " ".join(f"{label:>15s}" for label in labels))
    for item in result["levels"]:
        cells = []
        for label in labels:
            value = item["length_buckets"][label][
                "residual_energy_reduction_fraction"
            ]
            cells.append(f"{value:15.4f}" if value is not None else f"{'n/a':>15s}")
        print(f"L{item['level']:02d}  " + " ".join(cells))


def main() -> int:
    args = parse_args()
    for checkpoint_path in args.checkpoint:
        analyze_checkpoint(args, checkpoint_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
