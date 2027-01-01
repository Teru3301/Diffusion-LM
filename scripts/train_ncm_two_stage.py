#!/usr/bin/env python3
"""Train the NCM tokenizer with a continuous-AE warm-up followed by residual VQ.

Stage 1 trains only Encoder + Decoder on continuous latents.
Stage 2 transfers those weights, initializes the residual codebooks from
real encoder residuals with sequential k-means, then fine-tunes the complete
NCMTokenizer using reconstruction CE + commitment loss.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cdlm.ncm_tokenizer import NCMTokenizer, NCMTokenizerConfig
from cdlm.ncm_tokenizer.model import Decoder, Encoder
from cdlm.ncm_tokenizer.config import default_levels
from cdlm.ncm_tokenizer.gaussian import (
    GaussianMomentAccumulator,
    gaussian_moment_regularizer,
)
from scripts.train_ncm_tokenizer import (
    TokenChunkDataset,
    autocast_context,
    build_learning_rate_scale,
    choose_device,
    choose_training_prefix,
    compute_reconstruction_objective,
    evaluate as evaluate_quantized,
    initialize_codebooks_from_data,
    make_config,
    reconstruction_loss,
    write_jsonl,
)


class ContinuousAutoencoder(nn.Module):
    """The Stage-1 encoder/decoder pair; deliberately contains no quantizer."""

    def __init__(self, config: NCMTokenizerConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        if input_ids.ndim != 2 or input_ids.shape[1] != self.config.context_length:
            raise ValueError(
                f"input_ids must have shape [batch, {self.config.context_length}]"
            )
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must match input_ids shape")
        padding_mask = ~attention_mask.to(
            device=input_ids.device, dtype=torch.bool
        )
        latents = self.encoder(input_ids, padding_mask)
        logits = self.decoder(latents, padding_mask)
        return logits, latents


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ncm-wikipedia-ru-128"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/ncm-russian-tokenizer-128-d384-two-stage"))
    parser.add_argument(
        "--stage1-checkpoint",
        type=Path,
        default=None,
        help="Reuse an existing continuous Stage-1 checkpoint and run Stage 2 only.",
    )
    parser.add_argument(
        "--stage1-only",
        action="store_true",
        help="Train/evaluate Stage 1, save its checkpoints, and exit before Stage 2.",
    )
    parser.add_argument(
        "--stage1-gaussian-mean-weight",
        type=float,
        default=0.0,
        help="Stage-1 zero-mean penalty on continuous encoder latents.",
    )
    parser.add_argument(
        "--stage1-gaussian-variance-weight",
        type=float,
        default=0.0,
        help="Stage-1 unit per-channel variance penalty on continuous encoder latents.",
    )
    parser.add_argument(
        "--stage1-gaussian-correlation-weight",
        type=float,
        default=0.0,
        help="Stage-1 off-diagonal channel-correlation penalty on continuous encoder latents.",
    )
    parser.add_argument(
        "--stage1-gaussian-ramp-steps",
        type=int,
        default=2_000,
        help="Linear Stage-1 Gaussian-loss warm-in; zero enables the configured weights immediately.",
    )
    parser.add_argument(
        "--stage1-gaussian-diagnostics",
        action="store_true",
        help="Collect global latent moment diagnostics on Stage-1 validation, even when losses are disabled.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    # D384: keep the successful NCM-128 hierarchy and recipe fixed; only the
    # training schedule changes to introduce the continuous warm-up.
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--embed-dim", type=int, default=384)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--encoder-layers", type=int, default=0)
    parser.add_argument("--decoder-layers", type=int, default=1)
    parser.add_argument("--use-qk-norm", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--codebook-size", type=int, default=4096)
    parser.add_argument("--levels", type=str, default=None)
    parser.add_argument("--commitment-cost", type=float, default=0.25)
    parser.add_argument("--ema-decay", type=float, default=0.9801)
    parser.add_argument("--restart-threshold", type=float, default=0.0)
    parser.add_argument("--fine-drop-prob", type=float, default=0.5)
    parser.add_argument("--fine-drop-min-keep", type=int, default=1)
    parser.add_argument(
        "--prefix-sampling-strategy",
        choices=("legacy_nested_dropout", "uniform"),
        default="legacy_nested_dropout",
    )
    parser.add_argument(
        "--final-prefix-ce-weight",
        type=float,
        default=1.0,
        help="Auxiliary full-prefix CE weight when a shorter prefix was sampled.",
    )
    parser.add_argument(
        "--gaussian-final-weight",
        type=float,
        default=0.0,
        help=(
            "Weight of moment matching on the full cumulative L12 output. "
            "Zero disables Gaussian regularization and preserves the baseline objective."
        ),
    )
    parser.add_argument(
        "--gaussian-residual-weight",
        type=float,
        default=0.0,
        help=(
            "Optional weight of level-wise residual moment matching. "
            "Zero disables residual regularization."
        ),
    )
    parser.add_argument(
        "--gaussian-ramp-steps",
        type=int,
        default=2_000,
        help="Linear warm-in period for Gaussian loss weights; zero enables them immediately.",
    )
    parser.add_argument(
        "--learned-l1-sampling",
        dest="learned_l1_sampling",
        action="store_true",
        help="Enable the NCM learned down/up sampler (default for D384).",
    )
    parser.add_argument(
        "--no-learned-l1-sampling",
        dest="learned_l1_sampling",
        action="store_false",
    )
    parser.set_defaults(learned_l1_sampling=True)
    parser.add_argument(
        "--learned-l1-cascade",
        dest="learned_l1_cascade",
        action="store_true",
    )
    parser.add_argument(
        "--no-learned-l1-cascade",
        dest="learned_l1_cascade",
        action="store_false",
    )
    parser.set_defaults(learned_l1_cascade=True)
    parser.add_argument("--learned-l1-cascade-base", type=int, default=4)
    parser.add_argument(
        "--learned-l1-cascade-norm",
        dest="learned_l1_cascade_norm",
        action="store_true",
        help="Insert upstream-compatible GroupNorm(8, D, affine=False) between L1 cascade stages.",
    )
    parser.add_argument(
        "--no-learned-l1-cascade-norm",
        dest="learned_l1_cascade_norm",
        action="store_false",
    )
    parser.set_defaults(learned_l1_cascade_norm=True)
    parser.add_argument(
        "--learned-l1-cascade-norm-final",
        dest="learned_l1_cascade_norm_final",
        action="store_true",
        help="Apply upstream-compatible GroupNorm(8, D, affine=False) after final L1 downsampling.",
    )
    parser.add_argument(
        "--no-learned-l1-cascade-norm-final",
        dest="learned_l1_cascade_norm_final",
        action="store_false",
    )
    parser.set_defaults(learned_l1_cascade_norm_final=True)

    parser.add_argument("--stage1-steps", type=int, default=15_000)
    parser.add_argument("--stage2-steps", type=int, default=30_000)
    parser.add_argument("--stage1-learning-rate", type=float, default=3e-4)
    parser.add_argument("--stage2-learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.999)
    parser.add_argument("--stage1-warmup-steps", type=int, default=1_000)
    parser.add_argument("--stage2-warmup-steps", type=int, default=2_000)
    parser.add_argument(
        "--stage2-schedule-steps",
        type=int,
        default=200_000,
        help="Stage-2 cosine LR horizon; may exceed the requested run stop step.",
    )
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-steps", type=int, default=1_000)
    parser.add_argument("--save-steps", type=int, default=1_000)
    parser.add_argument("--log-steps", type=int, default=25)
    parser.add_argument(
        "--eval-batches",
        type=int,
        default=32,
        help="Validation batches per evaluation; 0 evaluates the full split.",
    )

    parser.add_argument("--kmeans-init-batches", type=int, default=512)
    parser.add_argument("--kmeans-iters", type=int, default=10)
    parser.add_argument("--kmeans-max-vectors", type=int, default=8192)
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    positive = {
        "batch-size": args.batch_size,
        "grad-accum-steps": args.grad_accum_steps,
        "context-length": args.context_length,
        "embed-dim": args.embed_dim,
        "n-heads": args.n_heads,
        "decoder-layers": args.decoder_layers,
        "codebook-size": args.codebook_size,
        "stage1-steps": args.stage1_steps,
        "stage2-steps": args.stage2_steps,
        "eval-steps": args.eval_steps,
        "save-steps": args.save_steps,
        "log-steps": args.log_steps,
    }
    for name, value in positive.items():
        if value <= 0:
            parser.error(f"--{name} must be positive")
    if args.encoder_layers < 0:
        parser.error("--encoder-layers must be non-negative")
    if args.num_workers < 0 or args.eval_batches < 0:
        parser.error("--num-workers and --eval-batches must be non-negative")
    if args.stage1_learning_rate <= 0 or args.stage2_learning_rate <= 0:
        parser.error("stage learning rates must be positive")
    if args.weight_decay < 0:
        parser.error("--weight-decay must be non-negative")
    if not 0 <= args.adam_beta1 < 1 or not 0 <= args.adam_beta2 < 1:
        parser.error("Adam betas must be in [0, 1)")
    if args.max_grad_norm <= 0:
        parser.error("--max-grad-norm must be positive")
    if args.final_prefix_ce_weight < 0:
        parser.error("--final-prefix-ce-weight must be non-negative")
    if (
        not math.isfinite(args.gaussian_final_weight)
        or args.gaussian_final_weight < 0
    ):
        parser.error("--gaussian-final-weight must be finite and non-negative")
    if (
        not math.isfinite(args.gaussian_residual_weight)
        or args.gaussian_residual_weight < 0
    ):
        parser.error("--gaussian-residual-weight must be finite and non-negative")
    if args.gaussian_ramp_steps < 0:
        parser.error("--gaussian-ramp-steps must be non-negative")
    if args.stage1_only and args.stage1_checkpoint is not None:
        parser.error("--stage1-only cannot be combined with --stage1-checkpoint")
    stage1_gaussian_weights = (
        args.stage1_gaussian_mean_weight,
        args.stage1_gaussian_variance_weight,
        args.stage1_gaussian_correlation_weight,
    )
    if any(
        not math.isfinite(weight) or weight < 0
        for weight in stage1_gaussian_weights
    ):
        parser.error("Stage-1 Gaussian weights must be finite and non-negative")
    if args.stage1_gaussian_ramp_steps < 0:
        parser.error("--stage1-gaussian-ramp-steps must be non-negative")
    if args.kmeans_init_batches <= 0 or args.kmeans_iters <= 0:
        parser.error("k-means batches and iterations must be positive")
    if args.kmeans_max_vectors < args.codebook_size:
        parser.error("--kmeans-max-vectors must be at least --codebook-size")
    if args.batch_size * args.kmeans_init_batches < args.codebook_size:
        parser.error(
            "--batch-size * --kmeans-init-batches must provide at least "
            "--codebook-size vectors for the coarsest level"
        )
    if args.learned_l1_cascade and not args.learned_l1_sampling:
        parser.error("--learned-l1-cascade requires --learned-l1-sampling")
    if args.learned_l1_cascade_base < 2:
        parser.error("--learned-l1-cascade-base must be at least 2")
    if not 0 <= args.fine_drop_prob <= 1:
        parser.error("--fine-drop-prob must be in [0, 1]")
    if not 0 <= args.fine_drop_min_keep:
        parser.error("--fine-drop-min-keep must be non-negative")
    if args.stage1_warmup_steps < 0 or args.stage2_warmup_steps < 0:
        parser.error("warmup steps must be non-negative")
    if args.stage1_warmup_steps >= args.stage1_steps:
        parser.error("--stage1-warmup-steps must be below --stage1-steps")
    if args.stage2_schedule_steps < args.stage2_steps:
        parser.error("--stage2-schedule-steps must be >= --stage2-steps")
    if args.stage2_warmup_steps >= args.stage2_schedule_steps:
        parser.error("--stage2-warmup-steps must be below --stage2-schedule-steps")
    if args.min_learning_rate < 0 or args.min_learning_rate >= min(
        args.stage1_learning_rate, args.stage2_learning_rate
    ):
        parser.error("--min-learning-rate must be non-negative and below both stage LRs")

    if args.levels is None:
        args.levels = default_levels(args.context_length)
    else:
        try:
            args.levels = tuple(
                int(value.strip())
                for value in args.levels.split(",")
                if value.strip()
            )
        except ValueError as exc:
            parser.error(f"invalid --levels: {exc}")
        if not args.levels or args.levels[-1] != args.context_length:
            parser.error("the final --levels value must equal --context-length")
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def continuous_config_from_checkpoint(
    checkpoint: dict[str, Any],
) -> NCMTokenizerConfig:
    if checkpoint.get("stage") != "continuous":
        raise ValueError("Stage-1 checkpoint must have stage='continuous'")
    if "config" not in checkpoint:
        raise ValueError("Stage-1 checkpoint is missing its model config")
    return NCMTokenizerConfig.from_dict(checkpoint["config"])


def transfer_continuous_weights(
    checkpoint: dict[str, Any], model: NCMTokenizer
) -> None:
    """Load Stage-1 Encoder/Decoder weights into the quantized Stage-2 model."""
    saved_config = continuous_config_from_checkpoint(checkpoint)
    saved_values = saved_config.to_dict()
    target_values = model.config.to_dict()
    # These are quantizer-only, parameter-free GroupNorm options. They do not
    # alter the Stage-1 Encoder/Decoder architecture, so an older continuous
    # checkpoint may be transferred into a newly normalized Stage-2 quantizer.
    for key in ("learned_l1_cascade_norm", "learned_l1_cascade_norm_final"):
        saved_values.pop(key, None)
        target_values.pop(key, None)
    if saved_values != target_values:
        raise ValueError(
            "Stage-1 checkpoint configuration differs from Stage-2 configuration "
            "outside the quantizer-only L1 cascade normalization options"
        )
    if "encoder" not in checkpoint or "decoder" not in checkpoint:
        raise ValueError("Stage-1 checkpoint must contain encoder and decoder weights")
    model.encoder.load_state_dict(checkpoint["encoder"], strict=True)
    model.decoder.load_state_dict(checkpoint["decoder"], strict=True)


@torch.inference_mode()
def evaluate_continuous(
    model: ContinuousAutoencoder,
    loader: DataLoader,
    device: torch.device,
    pad_token_id: int,
    amp_enabled: bool,
    max_batches: int,
    include_gaussian_stats: bool = False,
) -> dict[str, float]:
    model.eval()
    gaussian_accumulator = (
        GaussianMomentAccumulator(model.config.embed_dim)
        if include_gaussian_stats
        else None
    )
    weighted_loss = 0.0
    correct_tokens = 0
    valid_tokens = 0
    exact_sequences = 0
    valid_sequences = 0
    for batch_index, input_ids in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = input_ids.ne(pad_token_id)
        count = int(attention_mask.sum().item())
        if count == 0:
            continue
        with autocast_context(device, amp_enabled):
            logits, latents = model(input_ids, attention_mask)
        if gaussian_accumulator is not None:
            gaussian_accumulator.update(latents, attention_mask)
        loss = reconstruction_loss(logits, input_ids, pad_token_id)
        predictions = logits.argmax(dim=-1)
        correct_tokens += int((predictions.eq(input_ids) & attention_mask).sum().item())
        weighted_loss += float(loss.item()) * count
        valid_tokens += count
        nonempty = attention_mask.any(dim=1)
        exact = ((predictions.eq(input_ids) | ~attention_mask).all(dim=1) & nonempty)
        exact_sequences += int(exact.sum().item())
        valid_sequences += int(nonempty.sum().item())
    if valid_tokens == 0 or valid_sequences == 0:
        raise RuntimeError("Validation loader yielded no non-padding tokens")
    metrics = {
        "val_ce": weighted_loss / valid_tokens,
        "val_token_accuracy": correct_tokens / valid_tokens,
        "val_sequence_accuracy": exact_sequences / valid_sequences,
        "validation_tokens": float(valid_tokens),
        "evaluation_sequences": float(valid_sequences),
    }
    if gaussian_accumulator is not None:
        gaussian_stats = gaussian_accumulator.compute(preserve_scale=False)
        metrics.update(
            {
                f"val_gaussian_latents_{name}": value
                for name, value in gaussian_stats.items()
            }
        )
    return metrics


def save_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_stage1_checkpoint(
    path: Path,
    *,
    model: ContinuousAutoencoder,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    config: NCMTokenizerConfig,
    global_step: int,
    best_validation_ce: float,
    data_metadata: dict[str, Any],
    examples_seen: int,
    valid_tokens_seen: int,
    args: argparse.Namespace,
) -> None:
    save_atomic(
        path,
        {
            "stage": "continuous",
            "encoder": model.encoder.state_dict(),
            "decoder": model.decoder.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config": config.to_dict(),
            "global_step": int(global_step),
            "best_validation_ce": float(best_validation_ce),
            "examples_seen": int(examples_seen),
            "valid_tokens_seen": int(valid_tokens_seen),
            "data_metadata": data_metadata,
            "gaussian_regularization": {
                "mean_weight": getattr(args, "stage1_gaussian_mean_weight", 0.0),
                "variance_weight": getattr(args, "stage1_gaussian_variance_weight", 0.0),
                "correlation_weight": getattr(args, "stage1_gaussian_correlation_weight", 0.0),
                "ramp_steps": getattr(args, "stage1_gaussian_ramp_steps", 2_000),
                "target": "N(0, I) moment matching on continuous encoder latents",
            },
        },
    )


def save_stage2_checkpoint(
    path: Path,
    *,
    model: NCMTokenizer,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    global_step: int,
    best_validation_ce: float,
    data_metadata: dict[str, Any],
    stage1_checkpoint: Path,
    args: argparse.Namespace,
    examples_seen: int,
    valid_tokens_seen: int,
) -> None:
    save_atomic(
        path,
        {
            "stage": "quantized",
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config": model.config.to_dict(),
            "global_step": int(global_step),
            "best_validation_loss": float(best_validation_ce),
            "best_validation_ce": float(best_validation_ce),
            "seed": args.seed,
            "prefix_sampling_strategy": args.prefix_sampling_strategy,
            "codebook_initialization": "kmeans_from_stage1_encoder_residuals",
            "kmeans_init_batches": args.kmeans_init_batches,
            "stage1_checkpoint": str(stage1_checkpoint),
            "final_prefix_ce_weight": args.final_prefix_ce_weight,
            "learned_l1_cascade_norm": model.config.learned_l1_cascade_norm,
            "learned_l1_cascade_norm_final": model.config.learned_l1_cascade_norm_final,
            "gaussian_final_weight": getattr(args, "gaussian_final_weight", 0.0),
            "gaussian_residual_weight": getattr(args, "gaussian_residual_weight", 0.0),
            "gaussian_ramp_steps": getattr(args, "gaussian_ramp_steps", 2_000),
            "adam_betas": [args.adam_beta1, args.adam_beta2],
            "physical_batch_size": args.batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "effective_batch_size": args.batch_size * args.grad_accum_steps,
            "examples_seen": int(examples_seen),
            "valid_tokens_seen": int(valid_tokens_seen),
            "data_metadata": data_metadata,
        },
    )


@torch.inference_mode()
def evaluate_gaussian_latents(
    model: NCMTokenizer,
    loader: DataLoader,
    device: torch.device,
    *,
    max_batches: int,
    include_residuals: bool,
) -> dict[str, float]:
    """Measure global Gaussian moment statistics on the validation stream."""
    model.eval()
    final_accumulator = GaussianMomentAccumulator(model.config.embed_dim)
    residual_accumulators = (
        [
            GaussianMomentAccumulator(model.config.embed_dim)
            for _ in model.config.levels
        ]
        if include_residuals
        else []
    )

    for batch_index, input_ids in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = input_ids.ne(model.config.pad_token_id)
        if not attention_mask.any():
            continue
        output = model(
            input_ids,
            attention_mask,
            selected_levels=model.config.num_levels,
            collect_residuals=include_residuals,
        )
        final_accumulator.update(output.z_hat, attention_mask)
        if include_residuals:
            for level_index, (residual, accumulator) in enumerate(
                zip(output.residual_inputs, residual_accumulators)
            ):
                level_valid = model.quantizer._resize_valid_mask(
                    attention_mask, residual.shape[1]
                )
                accumulator.update(residual, level_valid)

    final_stats = final_accumulator.compute(preserve_scale=False)
    if final_stats["count"] == 0:
        raise RuntimeError("Gaussian validation yielded no valid latent vectors")
    metrics = {
        f"val_gaussian_final_{name}": value
        for name, value in final_stats.items()
    }
    for level_index, accumulator in enumerate(residual_accumulators, 1):
        level_stats = accumulator.compute(preserve_scale=True)
        for name, value in level_stats.items():
            metrics[f"val_gaussian_residual_l{level_index}_{name}"] = value
    return metrics


def next_batch(loader: DataLoader, iterator):
    try:
        batch = next(iterator)
    except StopIteration:
        iterator = iter(loader)
        try:
            batch = next(iterator)
        except StopIteration as exc:
            raise RuntimeError("Training loader is empty") from exc
    return batch, iterator


def train_stage1(
    model: ContinuousAutoencoder,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    *,
    config: NCMTokenizerConfig,
    args: argparse.Namespace,
    device: torch.device,
    amp_enabled: bool,
    data_metadata: dict[str, Any],
) -> Path:
    stage_dir = args.run_dir / "stage1"
    checkpoint_dir = stage_dir / "checkpoints"
    metrics_path = stage_dir / "metrics.jsonl"
    optimizer = torch.optim.AdamW(
        list(model.encoder.parameters()) + list(model.decoder.parameters()),
        lr=args.stage1_learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.weight_decay,
    )
    lr_scale = build_learning_rate_scale(
        learning_rate=args.stage1_learning_rate,
        min_learning_rate=args.min_learning_rate,
        total_steps=args.stage1_steps,
        warmup_steps=args.stage1_warmup_steps,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    iterator = iter(train_loader)
    best_validation_ce = math.inf
    examples_seen = 0
    valid_tokens_seen = 0
    model.train()
    stage1_mean_weight = float(
        getattr(args, "stage1_gaussian_mean_weight", 0.0)
    )
    stage1_variance_weight = float(
        getattr(args, "stage1_gaussian_variance_weight", 0.0)
    )
    stage1_correlation_weight = float(
        getattr(args, "stage1_gaussian_correlation_weight", 0.0)
    )
    stage1_ramp_steps = int(getattr(args, "stage1_gaussian_ramp_steps", 2_000))
    stage1_gaussian_enabled = any(
        weight > 0.0
        for weight in (
            stage1_mean_weight,
            stage1_variance_weight,
            stage1_correlation_weight,
        )
    )
    collect_stage1_diagnostics = (
        stage1_gaussian_enabled
        or bool(getattr(args, "stage1_gaussian_diagnostics", False))
    )

    for step in range(1, args.stage1_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        micro_losses: list[float] = []
        reconstruction_losses: list[float] = []
        gaussian_losses: list[float] = []
        gaussian_mean_losses: list[float] = []
        gaussian_variance_losses: list[float] = []
        gaussian_correlation_losses: list[float] = []
        gaussian_ramp = (
            min(1.0, step / stage1_ramp_steps)
            if stage1_ramp_steps > 0
            else 1.0
        )
        micro_tokens = 0
        micro_examples = 0
        for _ in range(args.grad_accum_steps):
            input_ids, iterator = next_batch(train_loader, iterator)
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = input_ids.ne(config.pad_token_id)
            with autocast_context(device, amp_enabled):
                logits, latents = model(input_ids, attention_mask)
                reconstruction_objective = reconstruction_loss(
                    logits, input_ids, config.pad_token_id
                )
                gaussian_loss = reconstruction_objective.new_zeros(())
                gaussian_stats: dict[str, Tensor] = {}
                if stage1_gaussian_enabled:
                    gaussian_loss, gaussian_stats = gaussian_moment_regularizer(
                        latents,
                        attention_mask,
                        preserve_scale=False,
                        mean_weight=stage1_mean_weight,
                        variance_weight=stage1_variance_weight,
                        correlation_weight=stage1_correlation_weight,
                    )
                loss = reconstruction_objective + gaussian_ramp * gaussian_loss
            (loss / args.grad_accum_steps).backward()
            micro_losses.append(float(loss.detach().item()))
            reconstruction_losses.append(
                float(reconstruction_objective.detach().item())
            )
            gaussian_losses.append(float(gaussian_loss.detach().item()))
            if gaussian_stats:
                gaussian_mean_losses.append(
                    float(gaussian_stats["mean_loss"].detach().item())
                )
                gaussian_variance_losses.append(
                    float(gaussian_stats["variance_loss"].detach().item())
                )
                gaussian_correlation_losses.append(
                    float(gaussian_stats["correlation_loss"].detach().item())
                )
            micro_examples += int(input_ids.shape[0])
            micro_tokens += int(attention_mask.sum().item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        examples_seen += micro_examples
        valid_tokens_seen += micro_tokens
        train_loss = sum(micro_losses) / len(micro_losses)

        if step % args.log_steps == 0 or step == 1:
            write_jsonl(
                metrics_path,
                {
                    "phase": "continuous",
                    "event": "train",
                    "global_step": step,
                    "train_loss": train_loss,
                    "train_reconstruction_loss": (
                        sum(reconstruction_losses) / len(reconstruction_losses)
                    ),
                    "train_gaussian_loss": (
                        sum(gaussian_losses) / len(gaussian_losses)
                    ),
                    "train_gaussian_mean_loss": (
                        sum(gaussian_mean_losses) / len(gaussian_mean_losses)
                        if gaussian_mean_losses else 0.0
                    ),
                    "train_gaussian_variance_loss": (
                        sum(gaussian_variance_losses) / len(gaussian_variance_losses)
                        if gaussian_variance_losses else 0.0
                    ),
                    "train_gaussian_correlation_loss": (
                        sum(gaussian_correlation_losses) / len(gaussian_correlation_losses)
                        if gaussian_correlation_losses else 0.0
                    ),
                    "gaussian_ramp_factor": gaussian_ramp,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "examples_seen": examples_seen,
                    "valid_tokens_seen": valid_tokens_seen,
                },
            )

        should_evaluate = step % args.eval_steps == 0 or step == args.stage1_steps
        if should_evaluate:
            metrics = evaluate_continuous(
                model,
                validation_loader,
                device,
                config.pad_token_id,
                amp_enabled,
                args.eval_batches,
                include_gaussian_stats=collect_stage1_diagnostics,
            )
            record = {
                "phase": "continuous",
                "event": "validation",
                "global_step": step,
                **metrics,
            }
            write_jsonl(metrics_path, record)
            print(
                f"[stage 1/2] validation step {step}/{args.stage1_steps} "
                f"val_ce={metrics['val_ce']:.5f} "
                f"token_acc={metrics['val_token_accuracy']:.2%} "
                f"sequence_acc={metrics['val_sequence_accuracy']:.2%}"
            )
            if metrics["val_ce"] < best_validation_ce:
                best_validation_ce = metrics["val_ce"]
                save_stage1_checkpoint(
                    checkpoint_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config=config,
                    global_step=step,
                    best_validation_ce=best_validation_ce,
                    data_metadata=data_metadata,
                    examples_seen=examples_seen,
                    valid_tokens_seen=valid_tokens_seen,
                    args=args,
                )
            model.train()

        if step % args.save_steps == 0 or step == args.stage1_steps:
            save_stage1_checkpoint(
                checkpoint_dir / "latest.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config=config,
                global_step=step,
                best_validation_ce=best_validation_ce,
                data_metadata=data_metadata,
                examples_seen=examples_seen,
                valid_tokens_seen=valid_tokens_seen,
                args=args,
            )
        if step % args.log_steps == 0 or step == 1 or step == args.stage1_steps:
            print(
                f"[stage 1/2] step {step}/{args.stage1_steps} "
                f"loss={train_loss:.5f} "
                f"recon={sum(reconstruction_losses) / len(reconstruction_losses):.5f} "
                f"gaussian={sum(gaussian_losses) / len(gaussian_losses):.5f} "
                f"lr={optimizer.param_groups[0]['lr']:.3g}"
            )

    best_path = checkpoint_dir / "best.pt"
    if not best_path.is_file():
        raise RuntimeError("Stage 1 did not produce a best checkpoint")
    return best_path


def train_stage2(
    model: NCMTokenizer,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    *,
    args: argparse.Namespace,
    device: torch.device,
    amp_enabled: bool,
    data_metadata: dict[str, Any],
    stage1_checkpoint: Path,
) -> dict[str, float]:
    stage_dir = args.run_dir / "stage2"
    checkpoint_dir = stage_dir / "checkpoints"
    metrics_path = stage_dir / "metrics.jsonl"
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.stage2_learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.weight_decay,
    )
    lr_scale = build_learning_rate_scale(
        learning_rate=args.stage2_learning_rate,
        min_learning_rate=args.min_learning_rate,
        total_steps=args.stage2_schedule_steps,
        warmup_steps=args.stage2_warmup_steps,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    iterator = iter(train_loader)
    best_validation_ce = math.inf
    best_metrics: dict[str, float] = {}
    examples_seen = 0
    valid_tokens_seen = 0
    model.train()

    gaussian_final_weight = float(getattr(args, "gaussian_final_weight", 0.0))
    gaussian_residual_weight = float(
        getattr(args, "gaussian_residual_weight", 0.0)
    )
    gaussian_ramp_steps = int(getattr(args, "gaussian_ramp_steps", 2_000))

    for step in range(1, args.stage2_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total_losses: list[float] = []
        reconstruction_losses: list[float] = []
        commitment_losses: list[float] = []
        selected_ce_losses: list[float] = []
        final_aux_losses: list[float] = []
        gaussian_final_losses: list[float] = []
        gaussian_residual_losses: list[float] = []
        gaussian_final_mean_losses: list[float] = []
        gaussian_final_variance_losses: list[float] = []
        gaussian_final_correlation_losses: list[float] = []
        gaussian_residual_level_losses: list[list[float]] = [
            [] for _ in model.config.levels
        ]
        gaussian_ramp = (
            min(1.0, step / gaussian_ramp_steps)
            if gaussian_ramp_steps > 0
            else 1.0
        )
        micro_tokens = 0
        micro_examples = 0

        for _ in range(args.grad_accum_steps):
            input_ids, iterator = next_batch(train_loader, iterator)
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = input_ids.ne(model.config.pad_token_id)
            selected_levels = choose_training_prefix(
                model.config.num_levels,
                args.prefix_sampling_strategy,
                device,
            )
            with autocast_context(device, amp_enabled):
                output = model(
                    input_ids,
                    attention_mask,
                    selected_levels=selected_levels,
                    collect_residuals=gaussian_residual_weight > 0.0,
                )
                reconstruction_objective, selected_ce, final_aux_ce = (
                    compute_reconstruction_objective(
                        model,
                        output,
                        input_ids,
                        attention_mask,
                        model.config.pad_token_id,
                        args.final_prefix_ce_weight,
                    )
                )
                zero = output.commitment_loss.new_zeros(())
                final_gaussian_loss = zero
                residual_gaussian_loss = zero
                final_gaussian_stats: dict[str, Tensor] = {}
                residual_level_losses: list[Tensor] = []

                if gaussian_final_weight > 0.0:
                    final_gaussian_loss, final_gaussian_stats = (
                        gaussian_moment_regularizer(
                            output.z_hat_st,
                            attention_mask,
                            preserve_scale=False,
                        )
                    )

                if gaussian_residual_weight > 0.0:
                    for residual, level_length in zip(
                        output.residual_inputs, model.config.levels
                    ):
                        level_valid = model.quantizer._resize_valid_mask(
                            attention_mask, level_length
                        )
                        level_loss, _ = gaussian_moment_regularizer(
                            residual,
                            level_valid,
                            preserve_scale=True,
                        )
                        residual_level_losses.append(level_loss)
                    if residual_level_losses:
                        residual_gaussian_loss = torch.stack(
                            residual_level_losses
                        ).mean()

                gaussian_objective = gaussian_ramp * (
                    gaussian_final_weight * final_gaussian_loss
                    + gaussian_residual_weight * residual_gaussian_loss
                )
                loss = (
                    reconstruction_objective
                    + output.commitment_loss
                    + gaussian_objective
                )
            (loss / args.grad_accum_steps).backward()
            total_losses.append(float(loss.detach().item()))
            gaussian_final_losses.append(float(final_gaussian_loss.detach().item()))
            gaussian_residual_losses.append(
                float(residual_gaussian_loss.detach().item())
            )
            if final_gaussian_stats:
                gaussian_final_mean_losses.append(
                    float(final_gaussian_stats["mean_rms"].detach().item())
                )
                gaussian_final_variance_losses.append(
                    float(final_gaussian_stats["variance_loss"].detach().item())
                )
                gaussian_final_correlation_losses.append(
                    float(final_gaussian_stats["correlation_loss"].detach().item())
                )
            for level_index, level_loss in enumerate(residual_level_losses):
                gaussian_residual_level_losses[level_index].append(
                    float(level_loss.detach().item())
                )
            reconstruction_losses.append(float(reconstruction_objective.detach().item()))
            commitment_losses.append(float(output.commitment_loss.detach().item()))
            selected_ce_losses.append(float(selected_ce.detach().item()))
            final_aux_losses.append(
                0.0 if final_aux_ce is None else float(final_aux_ce.detach().item())
            )
            micro_examples += int(input_ids.shape[0])
            micro_tokens += int(attention_mask.sum().item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        examples_seen += micro_examples
        valid_tokens_seen += micro_tokens
        train_loss = sum(total_losses) / len(total_losses)

        if step % args.log_steps == 0 or step == 1:
            record = {
                "phase": "quantized",
                "event": "train",
                "global_step": step,
                "train_loss": train_loss,
                "train_reconstruction_loss": sum(reconstruction_losses) / len(reconstruction_losses),
                "train_selected_ce": sum(selected_ce_losses) / len(selected_ce_losses),
                "train_final_aux_ce": sum(final_aux_losses) / len(final_aux_losses),
                "train_commitment_loss": sum(commitment_losses) / len(commitment_losses),
                "train_gaussian_final_loss": (
                    sum(gaussian_final_losses) / len(gaussian_final_losses)
                ),
                "train_gaussian_residual_loss": (
                    sum(gaussian_residual_losses) / len(gaussian_residual_losses)
                ),
                "gaussian_ramp_factor": gaussian_ramp,
                "train_gaussian_final_mean_rms": (
                    sum(gaussian_final_mean_losses) / len(gaussian_final_mean_losses)
                    if gaussian_final_mean_losses else 0.0
                ),
                "train_gaussian_final_variance_loss": (
                    sum(gaussian_final_variance_losses) / len(gaussian_final_variance_losses)
                    if gaussian_final_variance_losses else 0.0
                ),
                "train_gaussian_final_correlation_loss": (
                    sum(gaussian_final_correlation_losses) / len(gaussian_final_correlation_losses)
                    if gaussian_final_correlation_losses else 0.0
                ),
                "learning_rate": optimizer.param_groups[0]["lr"],
                "examples_seen": examples_seen,
                "valid_tokens_seen": valid_tokens_seen,
            }
            for level_index, level_losses in enumerate(
                gaussian_residual_level_losses, 1
            ):
                if level_losses:
                    record[f"train_gaussian_residual_l{level_index}_loss"] = (
                        sum(level_losses) / len(level_losses)
                    )
            write_jsonl(metrics_path, record)

        should_evaluate = step % args.eval_steps == 0 or step == args.stage2_steps
        if should_evaluate:
            metrics = evaluate_quantized(
                model,
                validation_loader,
                device,
                model.config.pad_token_id,
                amp_enabled,
                max_batches=args.eval_batches,
            )
            metrics["val_mean_prefix_token_accuracy"] = sum(
                metrics[f"level_{index}_token_accuracy"]
                for index in range(1, model.config.num_levels + 1)
            ) / model.config.num_levels
            if gaussian_final_weight > 0.0 or gaussian_residual_weight > 0.0:
                metrics.update(
                    evaluate_gaussian_latents(
                        model,
                        validation_loader,
                        device,
                        max_batches=args.eval_batches,
                        include_residuals=gaussian_residual_weight > 0.0,
                    )
                )
            write_jsonl(
                metrics_path,
                {
                    "phase": "quantized",
                    "event": "validation",
                    "global_step": step,
                    **metrics,
                },
            )
            print(
                f"[stage 2/2] validation step {step}/{args.stage2_steps} "
                f"final_ce={metrics['val_final_ce']:.5f} "
                f"final_token_acc={metrics['val_final_token_accuracy']:.2%} "
                f"mean_prefix_token_acc="
                f"{metrics['val_mean_prefix_token_accuracy']:.2%} "
                f"final_sequence_acc="
                f"{metrics['val_final_sequence_accuracy']:.2%}"
            )
            validation_ce = metrics["val_final_ce"]
            if validation_ce < best_validation_ce:
                best_validation_ce = validation_ce
                best_metrics = dict(metrics)
                save_stage2_checkpoint(
                    checkpoint_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    global_step=step,
                    best_validation_ce=best_validation_ce,
                    data_metadata=data_metadata,
                    stage1_checkpoint=stage1_checkpoint,
                    args=args,
                    examples_seen=examples_seen,
                    valid_tokens_seen=valid_tokens_seen,
                )
            model.train()

        if step % args.save_steps == 0 or step == args.stage2_steps:
            save_stage2_checkpoint(
                checkpoint_dir / "latest.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                global_step=step,
                best_validation_ce=best_validation_ce,
                data_metadata=data_metadata,
                stage1_checkpoint=stage1_checkpoint,
                args=args,
                examples_seen=examples_seen,
                valid_tokens_seen=valid_tokens_seen,
            )
        if step % args.log_steps == 0 or step == 1 or step == args.stage2_steps:
            print(
                f"[stage 2/2] step {step}/{args.stage2_steps} "
                f"loss={train_loss:.5f} lr={optimizer.param_groups[0]['lr']:.3g}"
            )

    if not best_metrics:
        raise RuntimeError("Stage 2 did not produce a best checkpoint")
    return best_metrics


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)

    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise SystemExit(
            f"Missing {metadata_path}. Run scripts/prepare_ncm_data.py first."
        )
    data_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    sequence_length = int(data_metadata["sequence_length"])
    vocab_size = int(data_metadata["vocab_size"])
    pad_id = int(data_metadata["token_ids"]["[PAD]"])
    if sequence_length != args.context_length:
        raise SystemExit(
            f"Dataset sequence_length={sequence_length}, but "
            f"--context-length={args.context_length}."
        )

    config = make_config(args, vocab_size=vocab_size, pad_id=pad_id)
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
    if len(train_loader) == 0 or len(validation_loader) == 0:
        raise SystemExit("Training and validation splits must each contain a batch.")

    amp_enabled = args.amp == "bf16" and device.type == "cuda"
    if amp_enabled and not torch.cuda.is_bf16_supported():
        raise SystemExit("BF16 was requested, but this CUDA device does not support BF16.")
    if args.amp == "bf16" and device.type != "cuda":
        print("BF16 autocast is CUDA-only; continuing without autocast.")

    (args.run_dir / "config.json").write_text(
        json.dumps(
            {
                "model": config.to_dict(),
                "training": vars(args),
                "method": {
                    "stage1": (
                        "continuous Encoder -> Decoder; reconstruction CE plus "
                        "optional moment regularization on continuous encoder latents"
                    ),
                    "stage1_gaussian_regularization": {
                        "mean_weight": args.stage1_gaussian_mean_weight,
                        "variance_weight": args.stage1_gaussian_variance_weight,
                        "correlation_weight": args.stage1_gaussian_correlation_weight,
                        "ramp_steps": args.stage1_gaussian_ramp_steps,
                        "target": "N(0, I) moment matching before quantization",
                    },
                    "stage2": (
                        "initialize residual codebooks with sequential k-means from "
                        "Stage-1 encoder residuals; joint fine-tuning with "
                        "reconstruction CE + commitment loss and optional Gaussian "
                        "moment regularization on the final L12 output and residual inputs"
                    ),
                    "gaussian_regularization": {
                        "final_weight": args.gaussian_final_weight,
                        "residual_weight": args.gaussian_residual_weight,
                        "ramp_steps": args.gaussian_ramp_steps,
                        "final_target": "N(0, I) moment matching on the cumulative L12 output",
                        "residual_target": "per-level zero-mean/isotropic covariance while preserving each level's current average variance",
                    },
                    "learned_l1_cascade_normalization": {
                        "intermediate": config.learned_l1_cascade_norm,
                        "final_downsample": config.learned_l1_cascade_norm_final,
                        "groups": 8,
                        "affine": false,
                        "reference": "HazyResearch/ncm models/quant.py cascade normalization",
                    },
                },
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"device: {device}; BF16 autocast: {amp_enabled}")
    print(
        f"D384 config: context={config.context_length}, embed={config.embed_dim}, "
        f"heads={config.n_heads}, levels={config.levels}, "
        f"codebooks={config.codebook_sizes[0]} x {config.num_levels}"
    )
    print(
        f"effective batch: {args.batch_size * args.grad_accum_steps}; "
        f"stage1 steps: {args.stage1_steps}; stage2 steps: {args.stage2_steps}"
    )

    # Stage 1: train a continuous AE unless the caller supplied an existing
    # checkpoint. Reusing a checkpoint makes Stage-2 ablations comparable and
    # avoids rewriting the original Stage-1 run.
    if args.stage1_checkpoint is None:
        continuous_model = ContinuousAutoencoder(config).to(device)
        stage1_checkpoint = train_stage1(
            continuous_model,
            train_loader,
            validation_loader,
            config=config,
            args=args,
            device=device,
            amp_enabled=amp_enabled,
            data_metadata=data_metadata,
        )
        del continuous_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if args.stage1_only:
            print(f"Stage 1 complete; checkpoint saved at {stage1_checkpoint}")
            return 0
    else:
        stage1_checkpoint = args.stage1_checkpoint.expanduser()
        if not stage1_checkpoint.is_file():
            raise SystemExit(
                f"Stage-1 checkpoint not found: {stage1_checkpoint}"
            )
        print(f"Reusing Stage-1 checkpoint: {stage1_checkpoint}")

    # Stage 2: restore the continuous weights, fit residual codebooks, then
    # jointly optimize the encoder, decoder and trainable quantizer components.
    checkpoint = torch.load(
        stage1_checkpoint, map_location=device, weights_only=True
    )
    saved_metadata = checkpoint.get("data_metadata")
    if saved_metadata is not None and saved_metadata != data_metadata:
        raise SystemExit(
            "Stage-1 checkpoint dataset metadata differs from the selected "
            "dataset; refusing to mix training splits/tokenizers."
        )
    model = NCMTokenizer(config).to(device)
    transfer_continuous_weights(checkpoint, model)
    del checkpoint

    print(
        f"Initializing {config.num_levels} residual codebooks from "
        f"{args.kmeans_init_batches} calibration batches..."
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
    best_metrics = train_stage2(
        model,
        train_loader,
        validation_loader,
        args=args,
        device=device,
        amp_enabled=amp_enabled,
        data_metadata=data_metadata,
        stage1_checkpoint=stage1_checkpoint,
    )
    print(
        "Two-stage training complete. "
        f"Best Stage-2 val_final_ce={best_metrics['val_final_ce']:.6f}; "
        f"final_token_accuracy={best_metrics['val_final_token_accuracy']:.4%}; "
        f"mean_prefix_token_accuracy="
        f"{best_metrics['val_mean_prefix_token_accuracy']:.4%}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
