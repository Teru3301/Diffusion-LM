#!/usr/bin/env python3
"""Train the NCM multiscale residual VQ-VAE tokenizer on Russian text."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdlm.ncm_tokenizer import NCMTokenizer, NCMTokenizerConfig
from cdlm.ncm_tokenizer.config import default_levels


class TokenChunkDataset(Dataset):
    """Memory-mapped fixed-length token chunks written by prepare_ncm_data.py."""

    def __init__(self, path: Path, sequence_length: int) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        item_size = np.dtype(np.int32).itemsize
        file_size = path.stat().st_size
        row_bytes = sequence_length * item_size
        if file_size == 0 or file_size % row_bytes:
            raise RuntimeError(
                f"{path} size ({file_size}) is not a non-empty multiple "
                f"of sequence_length={sequence_length}"
            )
        self.data = np.memmap(
            path,
            mode="r",
            dtype=np.int32,
            shape=(file_size // row_bytes, sequence_length),
        )

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.from_numpy(self.data[index].copy()).long()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ncm-wikipedia-ru"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/ncm-russian-tokenizer"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help=(
            "Sequences per forward/EMA update. Gradient accumulation increases "
            "the optimizer batch but does not increase per-update EMA samples."
        ),
    )
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=2_000, help="0 means no step cap")
    parser.add_argument(
        "--schedule-steps",
        type=int,
        default=0,
        help=(
            "LR scheduler horizon independent of the run stop step; 0 uses "
            "the resolved training-step budget. Set this above --max-steps "
            "to preserve a longer-run LR schedule for a short pilot."
        ),
    )
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.999)
    parser.add_argument(
        "--final-prefix-ce-weight",
        type=float,
        default=0.0,
        help=(
            "Additional L12 reconstruction CE weight on microbatches whose "
            "sampled prefix is truncated; 0 preserves legacy behavior."
        ),
    )
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument(
        "--warmup-steps", type=int, default=None,
        help="Absolute warmup steps; overrides --warmup-ratio when provided.",
    )
    parser.add_argument(
        "--min-learning-rate", type=float, default=0.0,
        help="Cosine-decay LR floor in absolute learning-rate units.",
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-steps", type=int, default=250)
    parser.add_argument("--save-steps", type=int, default=250)
    parser.add_argument("--log-steps", type=int, default=25)
    parser.add_argument(
        "--eval-batches", type=int, default=100,
        help="Maximum quick-validation batches; 0 evaluates the entire split.",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vocab-size", type=int, default=16_000)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--encoder-layers", type=int, default=0)
    parser.add_argument("--decoder-layers", type=int, default=1)
    parser.add_argument(
        "--use-qk-norm",
        action="store_true",
        help="Apply per-head RMSNorm to decoder queries and keys.",
    )
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--codebook-size", type=int, default=4096)
    parser.add_argument(
        "--levels",
        type=str,
        default=None,
        help=(
            "Optional comma-separated coarse-to-fine sequence lengths. "
            "When omitted, the NCM 12-level schedule is scaled to --context-length."
        ),
    )
    parser.add_argument("--commitment-cost", type=float, default=0.25)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--restart-threshold", type=float, default=0.0)
    parser.add_argument(
        "--learned-l1-sampling",
        action="store_true",
        help="Use the original NCM learned down/up sampler on the coarsest level.",
    )
    parser.add_argument(
        "--learned-l1-cascade",
        action="store_true",
        help="Factor the learned L1 sampler into small strided convolution stages.",
    )
    parser.add_argument(
        "--learned-l1-cascade-base",
        type=int,
        default=4,
        help="Maximum preferred stride per stage in the learned L1 cascade.",
    )
    parser.add_argument("--fine-drop-prob", type=float, default=0.5)
    parser.add_argument("--fine-drop-min-keep", type=int, default=1)
    parser.add_argument(
        "--prefix-sampling-strategy",
        choices=("legacy_nested_dropout", "uniform"),
        default="legacy_nested_dropout",
        help=(
            "Training-only policy for choosing the reconstruction prefix. "
            "'uniform' samples one prefix uniformly from 1..num_levels; "
            "'legacy_nested_dropout' preserves the checkpoint-era behavior."
        ),
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--kmeans-init-batches",
        type=int,
        default=0,
        help="Initialize each EMA codebook from encoder residuals using this many training batches; 0 disables it.",
    )
    parser.add_argument("--kmeans-iters", type=int, default=10)
    parser.add_argument("--kmeans-max-vectors", type=int, default=8192)
    args = parser.parse_args()

    positive = {
        "batch-size": args.batch_size,
        "grad-accum-steps": args.grad_accum_steps,
        "epochs": args.epochs,
        "eval-steps": args.eval_steps,
        "save-steps": args.save_steps,
        "log-steps": args.log_steps,
        "context-length": args.context_length,
        "embed-dim": args.embed_dim,
        "n-heads": args.n_heads,
        "decoder-layers": args.decoder_layers,
        "codebook-size": args.codebook_size,
    }
    for name, value in positive.items():
        if value <= 0:
            parser.error(f"--{name} must be positive")
    if (
        args.max_steps < 0
        or args.schedule_steps < 0
        or args.num_workers < 0
        or args.kmeans_init_batches < 0
        or args.eval_batches < 0
    ):
        parser.error(
            "--max-steps, --schedule-steps, --num-workers, --kmeans-init-batches, and --eval-batches "
            "must be non-negative"
        )
    if args.kmeans_iters <= 0 or args.kmeans_max_vectors <= 0:
        parser.error("--kmeans-iters and --kmeans-max-vectors must be positive")
    if args.learned_l1_cascade and not args.learned_l1_sampling:
        parser.error("--learned-l1-cascade requires --learned-l1-sampling")
    if args.learned_l1_cascade_base < 2:
        parser.error("--learned-l1-cascade-base must be at least 2")
    if args.kmeans_init_batches > 0:
        if args.kmeans_max_vectors < args.codebook_size:
            parser.error(
                "--kmeans-max-vectors must be at least --codebook-size "
                "when k-means initialization is enabled"
            )
        if args.batch_size * args.kmeans_init_batches < args.codebook_size:
            parser.error(
                "--batch-size * --kmeans-init-batches must provide at least "
                "--codebook-size calibration sequences for the coarsest level"
            )
    if args.kmeans_init_batches > 0 and args.resume is not None:
        parser.error("--kmeans-init-batches cannot be combined with --resume")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("learning rate must be positive and weight decay non-negative")
    if not 0.0 <= args.adam_beta1 < 1.0:
        parser.error("--adam-beta1 must be in [0, 1)")
    if not 0.0 <= args.adam_beta2 < 1.0:
        parser.error("--adam-beta2 must be in [0, 1)")
    if args.final_prefix_ce_weight < 0.0:
        parser.error("--final-prefix-ce-weight must be non-negative")
    if not 0.0 <= args.warmup_ratio < 1.0:
        parser.error("--warmup-ratio must be in [0, 1)")
    if args.warmup_steps is not None and args.warmup_steps < 0:
        parser.error("--warmup-steps must be non-negative")
    if args.min_learning_rate < 0 or args.min_learning_rate >= args.learning_rate:
        parser.error("--min-learning-rate must be non-negative and below --learning-rate")
    if args.max_grad_norm <= 0:
        parser.error("--max-grad-norm must be positive")
    if args.levels is None:
        args.levels = default_levels(args.context_length)
    else:
        try:
            args.levels = tuple(
                int(part.strip()) for part in args.levels.split(",") if part.strip()
            )
        except ValueError as exc:
            parser.error(f"invalid --levels: {exc}")
        if not args.levels or args.levels[-1] != args.context_length:
            parser.error("the final --levels value must equal --context-length")
    return args


def choose_training_prefix(
    num_levels: int,
    strategy: str,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> int | None:
    """Choose the prefix used for text reconstruction in one microbatch.

    The legacy strategy returns None so the quantizer applies its original
    fine-level dropout behavior. Uniform sampling returns one integer in
    [1, num_levels], with every hierarchy prefix having equal probability.
    """
    if num_levels <= 0:
        raise ValueError("num_levels must be positive")
    if strategy == "legacy_nested_dropout":
        return None
    if strategy == "uniform":
        return int(
            torch.randint(
                1,
                num_levels + 1,
                (),
                device=device,
                generator=generator,
            ).item()
        )
    raise ValueError(f"Unsupported prefix sampling strategy: {strategy}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested, but CUDA is not available")
    return torch.device(name)


def make_config(args: argparse.Namespace, vocab_size: int, pad_id: int) -> NCMTokenizerConfig:
    levels = tuple(args.levels) if args.levels is not None else default_levels(args.context_length)
    return NCMTokenizerConfig(
        vocab_size=vocab_size,
        context_length=args.context_length,
        embed_dim=args.embed_dim,
        n_heads=args.n_heads,
        encoder_layers=args.encoder_layers,
        decoder_layers=args.decoder_layers,
        use_qk_norm=args.use_qk_norm,
        dropout=args.dropout,
        codebook_sizes=(args.codebook_size,) * len(levels),
        levels=levels,
        commitment_cost=args.commitment_cost,
        ema_decay=args.ema_decay,
        restart_threshold=args.restart_threshold,
        learned_l1_sampling=args.learned_l1_sampling,
        learned_l1_cascade=args.learned_l1_cascade,
        learned_l1_cascade_base=args.learned_l1_cascade_base,
        learned_l1_cascade_norm=bool(getattr(args, "learned_l1_cascade_norm", False)),
        learned_l1_cascade_norm_final=bool(
            getattr(args, "learned_l1_cascade_norm_final", False)
        ),
        fine_drop_prob=args.fine_drop_prob,
        fine_drop_min_keep=args.fine_drop_min_keep,
        pad_token_id=pad_id,
    )


def autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cpu", enabled=False)


def reconstruction_loss(
    logits: torch.Tensor, target: torch.Tensor, pad_token_id: int
) -> torch.Tensor:
    return F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        target.reshape(-1),
        ignore_index=pad_token_id,
    )


def compute_reconstruction_objective(
    model: NCMTokenizer,
    output,
    target: torch.Tensor,
    attention_mask: torch.Tensor,
    pad_token_id: int,
    final_prefix_ce_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Optionally supervise the final hierarchy prefix on every microbatch.

    The sampled-prefix CE is unchanged. When the sampled prefix is truncated,
    an additional decoder pass computes CE from the full L12 latent prefix.
    A zero weight exactly preserves the legacy objective, and a full-prefix
    sample is never counted twice.
    """
    if final_prefix_ce_weight < 0.0:
        raise ValueError("final_prefix_ce_weight must be non-negative")
    selected_ce = reconstruction_loss(output.logits, target, pad_token_id)
    if (
        final_prefix_ce_weight == 0.0
        or output.selected_levels == model.config.num_levels
    ):
        return selected_ce, selected_ce, None

    final_logits = model.decoder(output.latent_prefixes[-1], ~attention_mask)
    final_ce = reconstruction_loss(final_logits, target, pad_token_id)
    return selected_ce + final_prefix_ce_weight * final_ce, selected_ce, final_ce


@torch.no_grad()
def evaluate(
    model: NCMTokenizer,
    loader: DataLoader,
    device: torch.device,
    pad_token_id: int,
    amp_enabled: bool,
    max_batches: int = 0,
) -> dict[str, float]:
    """Aggregate reconstruction metrics over at most max_batches (0 = all)."""
    model.eval()
    level_loss_sums: list[float] | None = None
    level_correct: list[int] | None = None
    level_sequence_correct: list[int] | None = None
    codebook_counts: list[torch.Tensor] | None = None
    token_count = 0
    sequence_count = 0

    for batch_index, input_ids in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = input_ids.ne(pad_token_id)
        with autocast_context(device, amp_enabled):
            output = model(input_ids, attention_mask)
            prefix_logits = model.decode_multiscales(output.indices, attention_mask)

        if level_loss_sums is None:
            num_levels = len(prefix_logits)
            level_loss_sums = [0.0] * num_levels
            level_correct = [0] * num_levels
            level_sequence_correct = [0] * num_levels
            codebook_counts = [
                torch.zeros(book.codebook_size, device=device, dtype=torch.long)
                for book in model.quantizer.codebooks
            ]

        # A level position is valid if its resized receptive interval contains
        # at least one non-padding input token. Exclude every other assignment.
        for level_index, level_ids in enumerate(output.level_indices):
            level_valid = model.quantizer._resize_valid_mask(
                attention_mask, level_ids.shape[1]
            )
            valid_level_ids = level_ids[level_valid]
            codebook_counts[level_index] += torch.bincount(
                valid_level_ids,
                minlength=model.quantizer.codebooks[level_index].codebook_size,
            )

        valid_tokens = int(attention_mask.sum().item())
        nonempty_sequences = attention_mask.any(dim=1)
        valid_sequences = int(nonempty_sequences.sum().item())
        if valid_tokens == 0:
            continue
        token_count += valid_tokens
        sequence_count += valid_sequences

        for level_index, logits in enumerate(prefix_logits):
            loss = reconstruction_loss(logits, input_ids, pad_token_id)
            predictions = logits.argmax(dim=-1)
            correct = predictions.eq(input_ids) & attention_mask
            sequence_matches = (
                (predictions.eq(input_ids) | ~attention_mask).all(dim=1)
                & nonempty_sequences
            )
            level_loss_sums[level_index] += float(loss.item()) * valid_tokens
            level_correct[level_index] += int(correct.sum().item())
            level_sequence_correct[level_index] += int(sequence_matches.sum().item())

    if (
        not token_count
        or level_loss_sums is None
        or level_correct is None
        or level_sequence_correct is None
        or codebook_counts is None
    ):
        raise RuntimeError("Evaluation loader yielded no non-padding tokens")

    metrics: dict[str, float] = {
        "validation_tokens": float(token_count),
        "evaluation_sequences": float(sequence_count),
    }
    for index, (loss_sum, correct_count, sequence_correct_count) in enumerate(
        zip(level_loss_sums, level_correct, level_sequence_correct), 1
    ):
        metrics[f"level_{index}_ce"] = loss_sum / token_count
        metrics[f"level_{index}_token_accuracy"] = correct_count / token_count
        metrics[f"level_{index}_sequence_accuracy"] = (
            sequence_correct_count / sequence_count
        )
    final_level = len(level_loss_sums)
    metrics["val_final_ce"] = metrics[f"level_{final_level}_ce"]
    metrics["val_final_token_accuracy"] = metrics[
        f"level_{final_level}_token_accuracy"
    ]
    metrics["val_final_sequence_accuracy"] = metrics[
        f"level_{final_level}_sequence_accuracy"
    ]
    metrics["val_mean_prefix_ce"] = sum(level_loss_sums) / (
        token_count * len(level_loss_sums)
    )
    for level_index, counts in enumerate(codebook_counts, 1):
        assignment_count = int(counts.sum().item())
        probabilities = counts.float() / counts.sum().clamp_min(1.0)
        nonzero = probabilities > 0
        perplexity = torch.exp(
            -(probabilities[nonzero] * probabilities[nonzero].log()).sum()
        )
        used_count = int((counts > 0).sum().item())
        codebook_size = model.quantizer.codebooks[level_index - 1].codebook_size
        metrics[f"level_{level_index}_codebook_assignments"] = float(assignment_count)
        metrics[f"level_{level_index}_codebook_used"] = float(used_count)
        metrics[f"level_{level_index}_codebook_utilization"] = (
            used_count / codebook_size
        )
        metrics[f"level_{level_index}_codebook_perplexity"] = float(perplexity.item())
        metrics[f"level_{level_index}_codebook_effective_utilization"] = (
            float(perplexity.item()) / codebook_size
        )
    return metrics


@torch.no_grad()
def initialize_codebooks_from_data(
    model: NCMTokenizer,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    max_batches: int,
    max_vectors: int,
    kmeans_iters: int,
) -> None:
    """Sequentially k-means initialize each scale from real encoder residuals.

    Calibration encoder features are cached on CPU in FP16. Each level samples
    a bounded, approximately batch-balanced set of residual vectors, initializes
    its codebook, and then updates the cached residuals before the next level.
    This avoids keeping the full calibration corpus and all per-level vectors
    on the GPU, which is important for 4096-entry codebooks.
    """
    if max_batches <= 0:
        raise ValueError("max_batches must be positive for k-means initialization")
    if max_vectors <= 0:
        raise ValueError("max_vectors must be positive")

    model.eval()
    residuals: list[torch.Tensor] = []
    attention_masks: list[torch.Tensor] = []
    for batch_index, input_ids in enumerate(loader):
        if batch_index >= max_batches:
            break
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = input_ids.ne(model.config.pad_token_id)
        with autocast_context(device, amp_enabled):
            features = model.encoder(input_ids, ~attention_mask)
        # Keep the calibration cache off the accelerator. FP16 is sufficient
        # for codebook fitting and halves host-memory use versus FP32.
        residuals.append(features.detach().to(device="cpu", dtype=torch.float16))
        attention_masks.append(attention_mask.detach().to(device="cpu"))

    if not residuals:
        raise RuntimeError("No batches available for k-means initialization")

    quantizer = model.quantizer
    batches_seen = len(residuals)
    # Allocate an equal per-batch sample budget so long/fine levels do not
    # monopolize the K-means sample pool. The final pool is capped globally.
    vectors_per_batch = max(1, math.ceil(max_vectors / batches_seen))

    for level_index, level_length in enumerate(model.config.levels):
        vectors: list[torch.Tensor] = []
        for residual_cpu, attention_cpu in zip(residuals, attention_masks):
            residual = residual_cpu.to(device=device, dtype=torch.float32)
            attention_mask = attention_cpu.to(device=device, dtype=torch.bool)
            level_input = quantizer._downsample(residual, level_length)
            level_valid = quantizer._resize_valid_mask(
                attention_mask, level_length
            )
            valid_vectors = level_input[level_valid]
            if valid_vectors.shape[0] > vectors_per_batch:
                chosen = torch.randperm(
                    valid_vectors.shape[0], device=device
                )[:vectors_per_batch]
                valid_vectors = valid_vectors[chosen]
            if valid_vectors.numel():
                vectors.append(valid_vectors)

        if not vectors:
            raise RuntimeError(f"No valid residual vectors at level {level_index + 1}")
        samples = torch.cat(vectors, dim=0)
        if samples.shape[0] > max_vectors:
            chosen = torch.randperm(samples.shape[0], device=device)[:max_vectors]
            samples = samples[chosen]

        book = quantizer.codebooks[level_index]
        if samples.shape[0] < book.codebook_size:
            raise RuntimeError(
                f"Insufficient calibration vectors at level {level_index + 1}: "
                f"found {samples.shape[0]:,}, need at least {book.codebook_size:,}. "
                "Increase --kmeans-init-batches and/or --batch-size."
            )

        book.initialize_from_kmeans(samples, iterations=kmeans_iters)
        print(
            f"k-means initialized level {level_index + 1}/{len(model.config.levels)}: "
            f"{samples.shape[0]:,} vectors, "
            f"codebook={book.codebook_size}, "
            f"rms={samples.square().mean().sqrt().item():.4f}"
        )

        # Commit this scale's quantized representation to the CPU residual
        # cache before fitting the next, finer scale.
        for batch_index in range(len(residuals)):
            residual = residuals[batch_index].to(
                device=device, dtype=torch.float32
            )
            attention_mask = attention_masks[batch_index].to(
                device=device, dtype=torch.bool
            )
            level_input = quantizer._downsample(residual, level_length)
            level_valid = quantizer._resize_valid_mask(
                attention_mask, level_length
            )
            flat = level_input.reshape(-1, model.config.embed_dim)
            indices = book._distances(flat).argmin(dim=-1).view(
                level_input.shape[0], level_length
            )
            quantized = F.embedding(indices, book.embedding).masked_fill(
                ~level_valid.unsqueeze(-1), 0.0
            )
            contribution = quantizer._level_contribution(
                quantized,
                level_index,
                valid_mask=attention_mask,
            )
            # Replace each CPU cache entry immediately rather than holding both
            # old and new residual lists at once.
            residuals[batch_index] = (residual - contribution).detach().to(
                device="cpu", dtype=torch.float16
            )

    model.train()


def resolve_step_budgets(
    planned_steps: int,
    max_steps: int,
    schedule_steps: int,
) -> tuple[int, int]:
    """Resolve the actual run stop step and the independent LR schedule horizon."""
    if planned_steps <= 0 or max_steps < 0 or schedule_steps < 0:
        raise ValueError("planned_steps must be positive and step limits non-negative")
    training_steps = min(planned_steps, max_steps) if max_steps else planned_steps
    lr_schedule_steps = schedule_steps or training_steps
    if lr_schedule_steps < training_steps:
        raise ValueError(
            "schedule_steps must be zero or at least the resolved training-step budget"
        )
    return training_steps, lr_schedule_steps


def build_learning_rate_scale(
    learning_rate: float,
    min_learning_rate: float,
    total_steps: int,
    warmup_steps: int,
):
    """Build linear warmup followed by cosine decay to an absolute LR floor."""
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if min_learning_rate < 0 or min_learning_rate >= learning_rate:
        raise ValueError("min_learning_rate must be non-negative and below learning_rate")
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if not 0 <= warmup_steps < total_steps:
        raise ValueError("warmup_steps must be in [0, total_steps)")

    floor_scale = min_learning_rate / learning_rate
    decay_steps = max(1, total_steps - warmup_steps)

    def learning_rate_scale(step: int) -> float:
        step = max(0, int(step))
        if warmup_steps and step < warmup_steps:
            warmup_progress = (step + 1) / warmup_steps
            return floor_scale + (1.0 - floor_scale) * warmup_progress
        progress = (step - warmup_steps) / decay_steps
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return floor_scale + (1.0 - floor_scale) * cosine

    return learning_rate_scale


def restore_scheduler_lr_for_step(
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    global_step: int,
) -> None:
    """Rebase optimizer LR onto the current run's schedule after resume.

    LambdaLR does not serialize the lambda function itself. When extending a
    run with a larger --max-steps value, the newly constructed scheduler owns
    the new schedule, while the optimizer checkpoint may contain the old
    schedule's terminal LR. Restore the LR appropriate for the next update.
    """
    if len(optimizer.param_groups) != len(scheduler.lr_lambdas):
        raise RuntimeError("Optimizer and scheduler parameter groups do not match")
    learning_rates = []
    for group, base_lr, multiplier in zip(
        optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas
    ):
        if multiplier is None:
            raise RuntimeError("Cannot rebase a scheduler with a missing LR lambda")
        learning_rate = float(base_lr) * float(multiplier(global_step))
        group["lr"] = learning_rate
        learning_rates.append(learning_rate)
    scheduler._last_lr = learning_rates


def write_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_checkpoint(
    path: Path,
    *,
    model: NCMTokenizer,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    config: NCMTokenizerConfig,
    global_step: int,
    epoch: int,
    batch_in_epoch: int,
    best_validation_loss: float,
    args: argparse.Namespace,
    data_metadata: dict,
    examples_seen: int = 0,
    valid_tokens_seen: int = 0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "config": config.to_dict(),
        "global_step": global_step,
        "epoch": epoch,
        "batch_in_epoch": batch_in_epoch,
        "best_validation_loss": best_validation_loss,
        "seed": args.seed,
        "prefix_sampling_strategy": args.prefix_sampling_strategy,
        "codebook_initialization": (
            "kmeans" if args.kmeans_init_batches > 0 else "random"
        ),
        "kmeans_init_batches": args.kmeans_init_batches,
        "scheduler_total_steps": int(args.schedule_steps),
        "final_prefix_ce_weight": args.final_prefix_ce_weight,
        "adam_betas": [args.adam_beta1, args.adam_beta2],
        "physical_batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "effective_batch_size": args.batch_size * args.grad_accum_steps,
        "examples_seen": int(examples_seen),
        "valid_tokens_seen": int(valid_tokens_seen),
        "data_metadata": data_metadata,
    }
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)
    args.run_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise SystemExit(
            f"Missing {metadata_path}. Run scripts/prepare_ncm_data.py first."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    sequence_length = int(metadata["sequence_length"])
    vocab_size = int(metadata["vocab_size"])
    pad_id = int(metadata["token_ids"]["[PAD]"])
    if sequence_length != args.context_length:
        raise SystemExit(
            f"Dataset sequence_length={sequence_length}, but model context_length="
            f"{args.context_length}. Re-run data preparation with matching length."
        )
    if vocab_size != args.vocab_size:
        # The BPE trainer may produce fewer tokens than requested on a small
        # corpus. The actual vocabulary size in metadata is authoritative.
        args.vocab_size = vocab_size

    config = make_config(args, vocab_size, pad_id)
    train_dataset = TokenChunkDataset(args.data_dir / "train.bin", sequence_length)
    validation_dataset = TokenChunkDataset(
        args.data_dir / "validation.bin", sequence_length
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(train_dataset) >= args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    if len(train_loader) == 0:
        raise SystemExit("Training dataset is smaller than one batch.")

    model = NCMTokenizer(config).to(device)
    amp_enabled = (
        args.amp == "bf16"
        and device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )
    if args.amp == "bf16" and device.type == "cuda" and not amp_enabled:
        print("BF16 is not supported by this GPU; continuing in FP32.")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(args.adam_beta1, args.adam_beta2),
    )
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum_steps)
    planned_steps = steps_per_epoch * args.epochs
    try:
        training_steps, scheduler_total_steps = resolve_step_budgets(
            planned_steps, args.max_steps, args.schedule_steps
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if training_steps <= 0:
        raise SystemExit("No optimizer steps are planned.")

    warmup_steps = (
        args.warmup_steps
        if args.warmup_steps is not None
        else int(scheduler_total_steps * args.warmup_ratio)
    )
    if warmup_steps >= scheduler_total_steps:
        raise SystemExit(
            "warmup_steps must be below scheduler_total_steps="
            f"{scheduler_total_steps}"
        )
    learning_rate_scale = build_learning_rate_scale(
        learning_rate=args.learning_rate,
        min_learning_rate=args.min_learning_rate,
        total_steps=scheduler_total_steps,
        warmup_steps=warmup_steps,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_scale)

    global_step = 0
    start_epoch = 0
    resume_batch = 0
    checkpoint_epoch = 0
    checkpoint_batch = 0
    best_validation_loss = math.inf
    examples_seen = 0
    valid_tokens_seen = 0
    if args.resume is not None:
        if not args.resume.is_file():
            raise SystemExit(f"Checkpoint not found: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        saved_config = NCMTokenizerConfig.from_dict(checkpoint["config"])
        if saved_config != config:
            raise SystemExit("Checkpoint configuration differs from current arguments.")
        saved_betas = checkpoint.get("adam_betas", [0.9, 0.999])
        requested_betas = [args.adam_beta1, args.adam_beta2]
        if [float(value) for value in saved_betas] != requested_betas:
            raise SystemExit(
                "Optimizer betas differ from the checkpoint. Resume with the "
                "saved --adam-beta1/--adam-beta2 values or start a fresh run."
            )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        global_step = int(checkpoint["global_step"])
        examples_seen = int(
            checkpoint.get(
                "examples_seen",
                global_step * args.batch_size * args.grad_accum_steps,
            )
        )
        valid_tokens_seen = int(checkpoint.get("valid_tokens_seen", 0))
        start_epoch = int(checkpoint["epoch"])
        resume_batch = int(checkpoint.get("batch_in_epoch", 0))
        checkpoint_epoch = start_epoch
        checkpoint_batch = resume_batch
        best_validation_loss = float(
            checkpoint.get("best_validation_loss", math.inf)
        )
        saved_prefix_strategy = checkpoint.get(
            "prefix_sampling_strategy", "legacy_nested_dropout"
        )
        if saved_prefix_strategy != args.prefix_sampling_strategy:
            print(
                "Changing prefix sampling strategy from "
                f"{saved_prefix_strategy!r} to {args.prefix_sampling_strategy!r}."
            )
        if global_step < training_steps:
            restore_scheduler_lr_for_step(optimizer, scheduler, global_step)
        print(
            f"Resumed {args.resume} at optimizer step {global_step}; "
            f"next LR={optimizer.param_groups[0]['lr']:.8g}."
        )
    elif args.kmeans_init_batches > 0:
        print(
            f"Initializing codebooks with k-means from "
            f"{args.kmeans_init_batches} training batches..."
        )
        initialize_codebooks_from_data(
            model,
            train_loader,
            device,
            amp_enabled,
            args.kmeans_init_batches,
            args.kmeans_max_vectors,
            args.kmeans_iters,
        )

    print(f"device: {device}; BF16 autocast: {amp_enabled}")
    print(
        f"train chunks: {len(train_dataset):,}; validation chunks: "
        f"{len(validation_dataset):,}; vocab: {vocab_size:,}"
    )
    print(
        f"levels: {config.levels}; codebook sizes: {config.codebook_sizes}; "
        f"total codes per chunk: {config.total_codes}"
    )
    print(
        f"effective batch: {args.batch_size * args.grad_accum_steps}; "
        f"planned optimizer steps: {planned_steps:,}; "
        f"run stop step: {training_steps:,}; "
        f"LR scheduler horizon: {scheduler_total_steps:,}"
    )
    print(f"prefix sampling strategy: {args.prefix_sampling_strategy}")
    print(
        "learned L1 sampling: "
        f"{config.learned_l1_sampling}; cascade={config.learned_l1_cascade}; "
        f"base={config.learned_l1_cascade_base}"
    )
    (args.run_dir / "config.json").write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    checkpoint_dir = args.run_dir / "checkpoints"
    log_path = args.run_dir / "metrics.jsonl"
    stop_training = global_step >= training_steps

    for epoch in range(start_epoch, args.epochs):
        if stop_training:
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        pending_losses: list[float] = []
        pending_commitment_losses: list[float] = []
        pending_selected_levels: list[int] = []
        pending_prefix_perplexities: list[list[float]] = []
        pending_selected_ce_losses: list[float] = []
        pending_final_aux_ce_losses: list[float] = []
        pending_examples = 0
        pending_valid_tokens = 0
        last_batch_index = -1

        for batch_index, input_ids in enumerate(train_loader):
            last_batch_index = batch_index
            if epoch == start_epoch and batch_index < resume_batch:
                continue
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = input_ids.ne(pad_id)
            batch_examples = int(input_ids.shape[0])
            batch_valid_tokens = int(attention_mask.sum().item())
            examples_seen += batch_examples
            valid_tokens_seen += batch_valid_tokens
            pending_examples += batch_examples
            pending_valid_tokens += batch_valid_tokens
            accumulation_start = (
                batch_index // args.grad_accum_steps
            ) * args.grad_accum_steps
            accumulation_size = min(
                args.grad_accum_steps,
                len(train_loader) - accumulation_start,
            )

            selected_levels = choose_training_prefix(
                config.num_levels,
                args.prefix_sampling_strategy,
                device,
            )
            with autocast_context(device, amp_enabled):
                output = model(
                    input_ids,
                    attention_mask,
                    selected_levels=selected_levels,
                )
                reconstruction_objective, ce_loss, final_aux_ce = (
                    compute_reconstruction_objective(
                        model,
                        output,
                        input_ids,
                        attention_mask,
                        pad_id,
                        args.final_prefix_ce_weight,
                    )
                )
                loss = reconstruction_objective + output.commitment_loss

            (loss / accumulation_size).backward()
            pending_losses.append(float(loss.detach().item()))
            pending_selected_ce_losses.append(float(ce_loss.detach().item()))
            if final_aux_ce is not None:
                pending_final_aux_ce_losses.append(
                    float(final_aux_ce.detach().item())
                )
            pending_commitment_losses.append(
                float(output.commitment_loss.detach().item())
            )
            pending_selected_levels.append(int(output.selected_levels))
            pending_prefix_perplexities.append(
                [float(value.detach().item()) for value in output.perplexities]
            )

            accumulation_boundary = (
                (batch_index + 1) % args.grad_accum_steps == 0
                or batch_index + 1 == len(train_loader)
            )
            if not accumulation_boundary:
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % args.log_steps == 0:
                record = {
                    "event": "train",
                    "step": global_step,
                    "epoch": epoch + 1,
                    "prefix_sampling_strategy": args.prefix_sampling_strategy,
                    "train_loss": sum(pending_losses) / max(1, len(pending_losses)),
                    "selected_prefix_ce": sum(pending_selected_ce_losses)
                    / max(1, len(pending_selected_ce_losses)),
                    "final_aux_ce": (
                        sum(pending_final_aux_ce_losses)
                        / len(pending_final_aux_ce_losses)
                        if pending_final_aux_ce_losses else None
                    ),
                    "physical_batch_size": args.batch_size,
                    "grad_accum_steps": args.grad_accum_steps,
                    "effective_batch_size": args.batch_size * args.grad_accum_steps,
                    "adam_beta1": args.adam_beta1,
                    "adam_beta2": args.adam_beta2,
                    "final_prefix_ce_weight": args.final_prefix_ce_weight,
                    "window_examples": pending_examples,
                    "window_valid_tokens": pending_valid_tokens,
                    "examples_seen": examples_seen,
                    "valid_tokens_seen": valid_tokens_seen,
                    "learning_rate": scheduler.get_last_lr()[0],
                    "selected_levels": sum(pending_selected_levels)
                    / max(1, len(pending_selected_levels)),
                    "selected_levels_min": min(pending_selected_levels),
                    "selected_levels_max": max(pending_selected_levels),
                    "commitment_loss": sum(pending_commitment_losses)
                    / max(1, len(pending_commitment_losses)),
                    "prefix_perplexity": [
                        sum(values[level] for values in pending_prefix_perplexities)
                        / max(1, len(pending_prefix_perplexities))
                        for level in range(len(pending_prefix_perplexities[0]))
                    ],
                    "log_microbatches": len(pending_losses),
                }
                write_jsonl(log_path, record)
                print(json.dumps(record, ensure_ascii=False))
                pending_losses.clear()
                pending_commitment_losses.clear()
                pending_selected_levels.clear()
                pending_prefix_perplexities.clear()
                pending_selected_ce_losses.clear()
                pending_final_aux_ce_losses.clear()
                pending_examples = 0
                pending_valid_tokens = 0

            next_epoch = epoch + 1 if batch_index + 1 == len(train_loader) else epoch
            next_batch = 0 if next_epoch != epoch else batch_index + 1
            checkpoint_epoch = next_epoch
            checkpoint_batch = next_batch

            if global_step % args.eval_steps == 0:
                validation_metrics = evaluate(
                    model,
                    validation_loader,
                    device,
                    pad_id,
                    amp_enabled,
                    args.eval_batches,
                )
                model.train()
                improved = validation_metrics["val_final_ce"] < best_validation_loss
                if improved:
                    best_validation_loss = validation_metrics["val_final_ce"]
                    save_checkpoint(
                        checkpoint_dir / "best.pt",
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        config=config,
                        global_step=global_step,
                        epoch=next_epoch,
                        batch_in_epoch=next_batch,
                        best_validation_loss=best_validation_loss,
                        args=args,
                        data_metadata=metadata,
                        examples_seen=examples_seen,
                        valid_tokens_seen=valid_tokens_seen,
                    )
                validation_record = {
                    "event": "validation",
                    "step": global_step,
                    "epoch": epoch + 1,
                    "best_val_final_ce": best_validation_loss,
                    **validation_metrics,
                }
                write_jsonl(log_path, validation_record)
                print(json.dumps(validation_record, ensure_ascii=False))

            if global_step % args.save_steps == 0:
                save_checkpoint(
                    checkpoint_dir / "latest.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config=config,
                    global_step=global_step,
                    epoch=next_epoch,
                    batch_in_epoch=next_batch,
                    best_validation_loss=best_validation_loss,
                    args=args,
                    data_metadata=metadata,
                    examples_seen=examples_seen,
                    valid_tokens_seen=valid_tokens_seen,
                )

            if global_step >= training_steps:
                stop_training = True
                break

        if last_batch_index >= 0 and not stop_training:
            validation_metrics = evaluate(
                model,
                validation_loader,
                device,
                pad_id,
                amp_enabled,
                args.eval_batches,
            )
            model.train()
            improved = validation_metrics["val_final_ce"] < best_validation_loss
            if improved:
                best_validation_loss = validation_metrics["val_final_ce"]
                save_checkpoint(
                    checkpoint_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config=config,
                    global_step=global_step,
                    epoch=epoch + 1,
                    batch_in_epoch=0,
                    best_validation_loss=best_validation_loss,
                    args=args,
                    data_metadata=metadata,
                    examples_seen=examples_seen,
                    valid_tokens_seen=valid_tokens_seen,
                )
            write_jsonl(
                log_path,
                {
                    "event": "validation",
                    "step": global_step,
                    "epoch": epoch + 1,
                    "best_val_final_ce": best_validation_loss,
                    **validation_metrics,
                },
            )
            save_checkpoint(
                checkpoint_dir / "latest.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config=config,
                global_step=global_step,
                epoch=epoch + 1,
                batch_in_epoch=0,
                best_validation_loss=best_validation_loss,
                args=args,
                data_metadata=metadata,
                examples_seen=examples_seen,
                valid_tokens_seen=valid_tokens_seen,
            )

    # Always validate and write a checkpoint for the exact final model state,
    # even when max_steps is not divisible by eval_steps/save_steps.
    final_metrics = evaluate(
        model,
        validation_loader,
        device,
        pad_id,
        amp_enabled,
        args.eval_batches,
    )
    final_improved = final_metrics["val_final_ce"] < best_validation_loss
    if final_improved:
        best_validation_loss = final_metrics["val_final_ce"]
        save_checkpoint(
            checkpoint_dir / "best.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            global_step=global_step,
            epoch=checkpoint_epoch,
            batch_in_epoch=checkpoint_batch,
            best_validation_loss=best_validation_loss,
            args=args,
            data_metadata=metadata,
            examples_seen=examples_seen,
            valid_tokens_seen=valid_tokens_seen,
        )
    write_jsonl(
        log_path,
        {
            "event": "final_validation",
            "step": global_step,
            "best_val_final_ce": best_validation_loss,
            **final_metrics,
        },
    )
    save_checkpoint(
        checkpoint_dir / "latest.pt",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        global_step=global_step,
        epoch=checkpoint_epoch,
        batch_in_epoch=checkpoint_batch,
        best_validation_loss=best_validation_loss,
        args=args,
        data_metadata=metadata,
        examples_seen=examples_seen,
        valid_tokens_seen=valid_tokens_seen,
    )

    if not (checkpoint_dir / "latest.pt").is_file():
        save_checkpoint(
            checkpoint_dir / "latest.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            global_step=global_step,
            epoch=checkpoint_epoch,
            batch_in_epoch=checkpoint_batch,
            best_validation_loss=best_validation_loss,
            args=args,
            data_metadata=metadata,
            examples_seen=examples_seen,
            valid_tokens_seen=valid_tokens_seen,
        )
    if not (checkpoint_dir / "best.pt").is_file():
        save_checkpoint(
            checkpoint_dir / "best.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            global_step=global_step,
            epoch=checkpoint_epoch,
            batch_in_epoch=checkpoint_batch,
            best_validation_loss=best_validation_loss,
            args=args,
            data_metadata=metadata,
            examples_seen=examples_seen,
            valid_tokens_seen=valid_tokens_seen,
        )

    print(f"Training finished at step {global_step}.")
    print(f"Latest checkpoint: {checkpoint_dir / 'latest.pt'}")
    print(f"Best checkpoint:  {checkpoint_dir / 'best.pt'}")
    print(f"Metrics:           {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
