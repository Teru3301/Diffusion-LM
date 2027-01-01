#!/usr/bin/env python3
"""Train a Haar-wavelet EMA-quantized Stage 2 from a continuous checkpoint.

Stage 1 is reused unchanged. Stage 2 replaces NCM residual hierarchy with a
critically sampled Haar DWT, independent EMA codebooks per coefficient band,
and an exact inverse transform. Prefix training exposes progressively finer
wavelet bands to the shared text decoder.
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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cdlm.ncm_tokenizer.config import NCMTokenizerConfig
from cdlm.ncm_tokenizer.gaussian import GaussianMomentAccumulator, gaussian_moment_regularizer
from cdlm.ncm_tokenizer.wavelet import WaveletQuantizedAutoencoder
from scripts.train_ncm_tokenizer import (
    TokenChunkDataset,
    autocast_context,
    build_learning_rate_scale,
    choose_device,
    reconstruction_loss,
    write_jsonl,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage1-checkpoint",
        type=Path,
        default=Path(
            "runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final/"
            "stage1/checkpoints/best.pt"
        ),
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/ncm-wikipedia-ru-128"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/wavelet-haar-d384-stage2"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--wavelet-levels", type=int, default=3)
    parser.add_argument("--codebook-size", type=int, default=4096)
    parser.add_argument("--ema-decay", type=float, default=None)
    parser.add_argument("--ema-epsilon", type=float, default=None)
    parser.add_argument("--restart-threshold", type=float, default=0.0)
    parser.add_argument("--commitment-cost", type=float, default=None)
    parser.add_argument("--kmeans-init-batches", type=int, default=512)
    parser.add_argument("--kmeans-max-vectors", type=int, default=8192)
    parser.add_argument("--kmeans-iters", type=int, default=10)

    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.999)
    parser.add_argument("--warmup-steps", type=int, default=2_000)
    parser.add_argument(
        "--schedule-steps",
        type=int,
        default=None,
        help="Learning-rate schedule horizon; defaults to --steps.",
    )
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-steps", type=int, default=1_000)
    parser.add_argument("--save-steps", type=int, default=1_000)
    parser.add_argument("--log-steps", type=int, default=25)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument(
        "--prefix-sampling",
        choices=("uniform", "full"),
        default="uniform",
        help="Uniformly sample a coarse-to-fine band prefix, or always use every band.",
    )
    parser.add_argument("--gaussian-final-weight", type=float, default=0.1)
    parser.add_argument("--gaussian-ramp-steps", type=int, default=2_000)
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.schedule_steps is None:
        args.schedule_steps = args.steps

    positive = {
        "batch-size": args.batch_size,
        "grad-accum-steps": args.grad_accum_steps,
        "wavelet-levels": args.wavelet_levels,
        "codebook-size": args.codebook_size,
        "kmeans-init-batches": args.kmeans_init_batches,
        "kmeans-max-vectors": args.kmeans_max_vectors,
        "kmeans-iters": args.kmeans_iters,
        "steps": args.steps,
        "eval-steps": args.eval_steps,
        "save-steps": args.save_steps,
        "log-steps": args.log_steps,
        "schedule-steps": args.schedule_steps,
    }
    for name, value in positive.items():
        if value <= 0:
            parser.error(f"--{name} must be positive")
    if args.num_workers < 0 or args.eval_batches < 0:
        parser.error("--num-workers and --eval-batches must be non-negative")
    if args.schedule_steps < args.steps:
        parser.error("--schedule-steps must be greater than or equal to --steps")
    if not 0 <= args.warmup_steps < args.schedule_steps:
        parser.error("--warmup-steps must be in [0, schedule-steps)")
    if args.learning_rate <= 0 or args.min_learning_rate < 0:
        parser.error("learning rate must be positive and its floor non-negative")
    if args.min_learning_rate >= args.learning_rate:
        parser.error("--min-learning-rate must be below --learning-rate")
    if args.weight_decay < 0 or args.max_grad_norm <= 0:
        parser.error("--weight-decay must be non-negative and max-grad-norm positive")
    if not 0 <= args.adam_beta1 < 1 or not 0 <= args.adam_beta2 < 1:
        parser.error("Adam betas must be in [0, 1)")
    if args.restart_threshold < 0:
        parser.error("--restart-threshold must be non-negative")
    if args.kmeans_max_vectors < args.codebook_size:
        parser.error("--kmeans-max-vectors must be at least --codebook-size")
    if args.batch_size * args.kmeans_init_batches < args.codebook_size:
        parser.error(
            "--batch-size * --kmeans-init-batches must provide at least "
            "--codebook-size vectors per wavelet band"
        )
    if args.gaussian_final_weight < 0 or not math.isfinite(args.gaussian_final_weight):
        parser.error("--gaussian-final-weight must be finite and non-negative")
    if args.gaussian_ramp_steps < 0:
        parser.error("--gaussian-ramp-steps must be non-negative")
    if args.commitment_cost is not None and args.commitment_cost < 0:
        parser.error("--commitment-cost must be non-negative")
    if args.ema_decay is not None and not 0 < args.ema_decay < 1:
        parser.error("--ema-decay must be in (0, 1)")
    if args.ema_epsilon is not None and args.ema_epsilon <= 0:
        parser.error("--ema-epsilon must be positive")
    return args


def combine_stage2_losses(
    reconstruction_loss: torch.Tensor,
    commitment_loss: torch.Tensor,
    gaussian_loss: torch.Tensor,
    *,
    commitment_cost: float,
    gaussian_weight: float,
) -> torch.Tensor:
    """Combine Stage-2 losses with the configured VQ commitment coefficient."""
    return (
        reconstruction_loss
        + commitment_cost * commitment_loss
        + gaussian_weight * gaussian_loss
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def initialize_wavelet_codebooks(
    model: WaveletQuantizedAutoencoder,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    max_batches: int,
    max_vectors: int,
    iterations: int,
) -> None:
    """K-means initialize each independent wavelet-band codebook from Stage 1."""
    model.eval()
    samples_by_band: list[list[Tensor]] = [[] for _ in range(model.num_bands)]
    batches_seen = 0
    calibration_batches = min(max_batches, len(loader))
    if calibration_batches <= 0:
        raise RuntimeError("Training loader has no batches for codebook calibration")
    per_batch_budget = max(1, math.ceil(max_vectors / calibration_batches))

    for batch_index, input_ids in enumerate(loader):
        if batch_index >= max_batches:
            break
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = input_ids.ne(model.config.pad_token_id)
        with autocast_context(device, amp_enabled):
            features = model.encoder(input_ids, ~attention_mask)
            coefficients, masks = model.wavelet.analyze(features, attention_mask)
        batches_seen += 1
        for band_index, (values, valid) in enumerate(zip(coefficients, masks)):
            vectors = values[valid]
            if vectors.shape[0] > per_batch_budget:
                selection = torch.randperm(vectors.shape[0], device=device)[:per_batch_budget]
                vectors = vectors[selection]
            if vectors.numel():
                samples_by_band[band_index].append(
                    vectors.detach().to(device="cpu", dtype=torch.float16)
                )

    if batches_seen == 0:
        raise RuntimeError("No batches available for wavelet codebook calibration")
    for band_index, (sample_parts, codebook) in enumerate(
        zip(samples_by_band, model.codebooks), 1
    ):
        if not sample_parts:
            raise RuntimeError(f"No valid calibration vectors for wavelet band {band_index}")
        samples = torch.cat(sample_parts, dim=0)
        if samples.shape[0] > max_vectors:
            selection = torch.randperm(samples.shape[0])[:max_vectors]
            samples = samples[selection]
        if samples.shape[0] < codebook.codebook_size:
            raise RuntimeError(
                f"Wavelet band {band_index} has {samples.shape[0]} calibration vectors; "
                f"need {codebook.codebook_size}. Increase batch size/init batches."
            )
        samples = samples.to(device=device, dtype=torch.float32)
        codebook.initialize_from_kmeans(samples, iterations=iterations)
        print(
            f"k-means initialized wavelet band {band_index}/{model.num_bands}: "
            f"{samples.shape[0]:,} vectors, codebook={codebook.codebook_size}, "
            f"rms={samples.square().mean().sqrt().item():.5f}"
        )


@torch.inference_mode()
def evaluate(
    model: WaveletQuantizedAutoencoder,
    loader: DataLoader,
    device: torch.device,
    pad_token_id: int,
    amp_enabled: bool,
    max_batches: int,
) -> dict[str, float]:
    """Evaluate every coarse-to-fine wavelet prefix and its codebook usage."""
    model.eval()
    loss_sums = [0.0] * model.num_bands
    correct_counts = [0] * model.num_bands
    sequence_correct = [0] * model.num_bands
    code_counts = [
        torch.zeros(book.codebook_size, dtype=torch.long, device=device)
        for book in model.codebooks
    ]
    token_count = 0
    sequence_count = 0

    for batch_index, input_ids in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = input_ids.ne(pad_token_id)
        if not bool(attention_mask.any()):
            continue
        with autocast_context(device, amp_enabled):
            output = model(input_ids, attention_mask, selected_bands=model.num_bands)
            prefix_logits = model.decode_prefixes(output.band_indices, attention_mask)

        valid_tokens = int(attention_mask.sum().item())
        nonempty = attention_mask.any(dim=1)
        valid_sequences = int(nonempty.sum().item())
        token_count += valid_tokens
        sequence_count += valid_sequences

        for band_index, (ids, valid, counts) in enumerate(
            zip(output.band_indices, output.band_masks, code_counts)
        ):
            counts += torch.bincount(
                ids[valid], minlength=model.codebooks[band_index].codebook_size
            )
        for depth, logits in enumerate(prefix_logits):
            loss = reconstruction_loss(logits, input_ids, pad_token_id)
            predictions = logits.argmax(dim=-1)
            correct_counts[depth] += int(
                (predictions.eq(input_ids) & attention_mask).sum().item()
            )
            exact = (
                (predictions.eq(input_ids) | ~attention_mask).all(dim=1) & nonempty
            )
            sequence_correct[depth] += int(exact.sum().item())
            loss_sums[depth] += float(loss.item()) * valid_tokens

    if token_count == 0 or sequence_count == 0:
        raise RuntimeError("Validation loader yielded no non-padding tokens")

    metrics: dict[str, float] = {
        "validation_tokens": float(token_count),
        "evaluation_sequences": float(sequence_count),
    }
    for depth in range(model.num_bands):
        metrics[f"band_prefix_{depth + 1}_ce"] = loss_sums[depth] / token_count
        metrics[f"band_prefix_{depth + 1}_token_accuracy"] = (
            correct_counts[depth] / token_count
        )
        metrics[f"band_prefix_{depth + 1}_sequence_accuracy"] = (
            sequence_correct[depth] / sequence_count
        )
    metrics["val_final_ce"] = metrics[f"band_prefix_{model.num_bands}_ce"]
    metrics["val_final_token_accuracy"] = metrics[
        f"band_prefix_{model.num_bands}_token_accuracy"
    ]
    metrics["val_final_sequence_accuracy"] = metrics[
        f"band_prefix_{model.num_bands}_sequence_accuracy"
    ]
    metrics["val_mean_prefix_ce"] = sum(loss_sums) / (token_count * model.num_bands)
    metrics["val_mean_prefix_token_accuracy"] = sum(
        metrics[f"band_prefix_{depth}_token_accuracy"]
        for depth in range(1, model.num_bands + 1)
    ) / model.num_bands

    for band_index, counts in enumerate(code_counts, 1):
        used = counts > 0
        probabilities = counts.float() / counts.sum().clamp_min(1)
        positive = probabilities > 0
        perplexity = torch.exp(
            -(probabilities[positive] * probabilities[positive].log()).sum()
        )
        metrics[f"band_{band_index}_codebook_used"] = float(used.sum().item())
        metrics[f"band_{band_index}_codebook_utilization"] = (
            float(used.sum().item()) / model.codebooks[band_index - 1].codebook_size
        )
        metrics[f"band_{band_index}_codebook_perplexity"] = float(perplexity.item())
    return metrics


@torch.inference_mode()
def evaluate_gaussian_output(
    model: WaveletQuantizedAutoencoder,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    max_batches: int,
) -> dict[str, float]:
    """Measure moments of the decoded full-band latent interface."""
    model.eval()
    accumulator = GaussianMomentAccumulator(model.config.embed_dim)
    for batch_index, input_ids in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = input_ids.ne(model.config.pad_token_id)
        with autocast_context(device, amp_enabled):
            output = model(input_ids, attention_mask, selected_bands=model.num_bands)
        accumulator.update(output.z_hat_st, attention_mask)
    stats = accumulator.compute(preserve_scale=False)
    return {f"val_gaussian_final_{name}": value for name, value in stats.items()}


def save_checkpoint(
    path: Path,
    *,
    model: WaveletQuantizedAutoencoder,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    best_validation_ce: float,
    best_metrics: dict[str, float],
    data_metadata: dict[str, Any],
    stage1_checkpoint: Path,
    args: argparse.Namespace,
    examples_seen: int,
    valid_tokens_seen: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "stage": "wavelet_quantized",
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config": model.config.to_dict(),
            "wavelet": {
                "family": "orthonormal_haar_dwt",
                "levels": model.wavelet.levels,
                "num_bands": model.num_bands,
                "band_order": [
                    "A_L",
                    *[f"D_{level}" for level in range(model.wavelet.levels - 1, 0, -1)],
                ],
                "codebook_size_per_band": model.codebook_size,
                "quantization": "independent_ema_vq_per_band",
                "prefix_policy": "coarse_approximation_then_finer_details",
            },
            "global_step": int(step),
            "best_validation_ce": float(best_validation_ce),
            "best_validation_metrics": best_metrics,
            "seed": int(args.seed),
            "stage1_checkpoint": str(stage1_checkpoint),
            "kmeans_init_batches": int(args.kmeans_init_batches),
            "kmeans_max_vectors": int(args.kmeans_max_vectors),
            "kmeans_iters": int(args.kmeans_iters),
            "gaussian_final_weight": float(args.gaussian_final_weight),
            "gaussian_ramp_steps": int(args.gaussian_ramp_steps),
            "examples_seen": int(examples_seen),
            "valid_tokens_seen": int(valid_tokens_seen),
            "data_metadata": data_metadata,
        },
        temporary,
    )
    temporary.replace(path)


def train_stage2(
    model: WaveletQuantizedAutoencoder,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    *,
    args: argparse.Namespace,
    device: torch.device,
    amp_enabled: bool,
    data_metadata: dict[str, Any],
) -> dict[str, float]:
    stage_dir = args.run_dir / "stage2"
    checkpoint_dir = stage_dir / "checkpoints"
    metrics_path = stage_dir / "metrics.jsonl"
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.weight_decay,
    )
    lr_scale = build_learning_rate_scale(
        learning_rate=args.learning_rate,
        min_learning_rate=args.min_learning_rate,
        total_steps=args.schedule_steps,
        warmup_steps=args.warmup_steps,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    iterator = iter(train_loader)
    best_validation_ce = math.inf
    best_metrics: dict[str, float] = {}
    examples_seen = 0
    valid_tokens_seen = 0
    model.train()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []
        reconstruction_losses: list[float] = []
        commitment_losses: list[float] = []
        weighted_commitment_losses: list[float] = []
        gaussian_losses: list[float] = []
        gaussian_ramp = (
            min(1.0, step / args.gaussian_ramp_steps)
            if args.gaussian_ramp_steps > 0 else 1.0
        )
        micro_examples = 0
        micro_tokens = 0
        selected_bands_values: list[int] = []

        for _ in range(args.grad_accum_steps):
            try:
                input_ids = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                try:
                    input_ids = next(iterator)
                except StopIteration as exc:
                    raise RuntimeError("Training loader is empty") from exc
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = input_ids.ne(model.config.pad_token_id)
            if args.prefix_sampling == "uniform":
                selected_bands = int(
                    torch.randint(1, model.num_bands + 1, (), device=device).item()
                )
            else:
                selected_bands = model.num_bands
            selected_bands_values.append(selected_bands)

            with autocast_context(device, amp_enabled):
                output = model(input_ids, attention_mask, selected_bands=selected_bands)
                reconstruction = reconstruction_loss(
                    output.logits, input_ids, model.config.pad_token_id
                )
                gaussian_loss = reconstruction.new_zeros(())
                if args.gaussian_final_weight > 0:
                    gaussian_loss, _ = gaussian_moment_regularizer(
                        output.z_hat_st, attention_mask, preserve_scale=False
                    )
                loss = combine_stage2_losses(
                    reconstruction,
                    output.commitment_loss,
                    gaussian_loss,
                    commitment_cost=model.commitment_cost,
                    gaussian_weight=gaussian_ramp * args.gaussian_final_weight,
                )
            (loss / args.grad_accum_steps).backward()
            losses.append(float(loss.detach().item()))
            reconstruction_losses.append(float(reconstruction.detach().item()))
            commitment_value = float(output.commitment_loss.detach().item())
            commitment_losses.append(commitment_value)
            weighted_commitment_losses.append(model.commitment_cost * commitment_value)
            gaussian_losses.append(float(gaussian_loss.detach().item()))
            micro_examples += int(input_ids.shape[0])
            micro_tokens += int(attention_mask.sum().item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        examples_seen += micro_examples
        valid_tokens_seen += micro_tokens

        if step % args.log_steps == 0 or step == 1:
            write_jsonl(
                metrics_path,
                {
                    "phase": "wavelet_quantized",
                    "event": "train",
                    "global_step": step,
                    "train_loss": sum(losses) / len(losses),
                    "train_reconstruction_loss": sum(reconstruction_losses) / len(reconstruction_losses),
                    "train_commitment_loss": sum(commitment_losses) / len(commitment_losses),
                    "train_weighted_commitment_loss": (
                        sum(weighted_commitment_losses) / len(weighted_commitment_losses)
                    ),
                    "train_gaussian_final_loss": sum(gaussian_losses) / len(gaussian_losses),
                    "gaussian_ramp_factor": gaussian_ramp,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "examples_seen": examples_seen,
                    "valid_tokens_seen": valid_tokens_seen,
                    "selected_bands": selected_bands_values,
                },
            )

        if step % args.eval_steps == 0 or step == args.steps:
            metrics = evaluate(
                model, validation_loader, device,
                model.config.pad_token_id, amp_enabled, args.eval_batches,
            )
            if args.gaussian_final_weight > 0:
                metrics.update(
                    evaluate_gaussian_output(
                        model, validation_loader, device, amp_enabled, args.eval_batches
                    )
                )
            write_jsonl(
                metrics_path,
                {
                    "phase": "wavelet_quantized",
                    "event": "validation",
                    "global_step": step,
                    **metrics,
                },
            )
            print(
                f"[wavelet stage 2] step {step}/{args.steps} "
                f"final_ce={metrics['val_final_ce']:.5f} "
                f"token_acc={metrics['val_final_token_accuracy']:.2%} "
                f"prefix_ce={metrics['val_mean_prefix_ce']:.5f} "
                f"sequence_acc={metrics['val_final_sequence_accuracy']:.2%}"
            )
            if metrics["val_final_ce"] < best_validation_ce:
                best_validation_ce = metrics["val_final_ce"]
                best_metrics = dict(metrics)
                save_checkpoint(
                    checkpoint_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    best_validation_ce=best_validation_ce,
                    best_metrics=best_metrics,
                    data_metadata=data_metadata,
                    stage1_checkpoint=args.stage1_checkpoint,
                    args=args,
                    examples_seen=examples_seen,
                    valid_tokens_seen=valid_tokens_seen,
                )
            model.train()

        if step % args.save_steps == 0 or step == args.steps:
            save_checkpoint(
                checkpoint_dir / "latest.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=step,
                best_validation_ce=best_validation_ce,
                best_metrics=best_metrics,
                data_metadata=data_metadata,
                stage1_checkpoint=args.stage1_checkpoint,
                args=args,
                examples_seen=examples_seen,
                valid_tokens_seen=valid_tokens_seen,
            )

    if not best_metrics:
        raise RuntimeError("Wavelet Stage 2 did not produce a validation checkpoint")
    return best_metrics


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    args.stage1_checkpoint = args.stage1_checkpoint.expanduser()
    if not args.stage1_checkpoint.is_file():
        raise SystemExit(f"Stage-1 checkpoint not found: {args.stage1_checkpoint}")
    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise SystemExit(
            f"Missing {metadata_path}. Run scripts/prepare_ncm_data.py first."
        )
    data_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(
        args.stage1_checkpoint.expanduser(), map_location="cpu", weights_only=True
    )
    if checkpoint.get("stage") != "continuous":
        raise SystemExit("Expected a Stage-1 checkpoint with stage='continuous'.")
    if not all(key in checkpoint for key in ("config", "encoder", "decoder")):
        raise SystemExit("Stage-1 checkpoint must contain config, encoder, and decoder.")
    saved_metadata = checkpoint.get("data_metadata")
    if saved_metadata is not None and saved_metadata != data_metadata:
        raise SystemExit(
            "Stage-1 checkpoint dataset metadata differs from the selected dataset."
        )

    config = NCMTokenizerConfig.from_dict(checkpoint["config"])
    stage1_global_step = int(checkpoint.get("global_step", 0))
    sequence_length = int(data_metadata["sequence_length"])
    if sequence_length != config.context_length:
        raise SystemExit(
            f"Dataset sequence_length={sequence_length}, "
            f"Stage-1 context_length={config.context_length}."
        )
    if int(data_metadata["vocab_size"]) != config.vocab_size:
        raise SystemExit("Dataset vocabulary size differs from the Stage-1 checkpoint.")
    pad_id = int(data_metadata["token_ids"]["[PAD]"])
    if pad_id != config.pad_token_id:
        raise SystemExit("Dataset PAD token differs from the Stage-1 checkpoint.")
    if sequence_length % (1 << args.wavelet_levels):
        raise SystemExit(
            f"sequence_length={sequence_length} must be divisible by "
            f"2**wavelet_levels={1 << args.wavelet_levels}."
        )
    if args.commitment_cost is not None:
        config = NCMTokenizerConfig.from_dict(
            {**config.to_dict(), "commitment_cost": args.commitment_cost}
        )

    device = choose_device(args.device)
    amp_enabled = args.amp == "bf16" and device.type == "cuda"
    if amp_enabled and not torch.cuda.is_bf16_supported():
        raise SystemExit("BF16 was requested, but this CUDA device does not support BF16.")
    if args.amp == "bf16" and device.type != "cuda":
        print("BF16 autocast is CUDA-only; continuing without autocast.")

    model = WaveletQuantizedAutoencoder(
        config,
        wavelet_levels=args.wavelet_levels,
        codebook_size=args.codebook_size,
        ema_decay=args.ema_decay,
        ema_epsilon=args.ema_epsilon,
        restart_threshold=args.restart_threshold,
    ).to(device)
    model.encoder.load_state_dict(checkpoint["encoder"], strict=True)
    model.decoder.load_state_dict(checkpoint["decoder"], strict=True)
    del checkpoint

    train_dataset = TokenChunkDataset(args.data_dir / "train.bin", sequence_length)
    validation_dataset = TokenChunkDataset(
        args.data_dir / "validation.bin", sequence_length
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        drop_last=len(train_dataset) >= args.batch_size,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    if len(train_loader) == 0 or len(validation_loader) == 0:
        raise SystemExit("Training and validation splits must each contain a batch.")

    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise SystemExit(
            f"Run directory is not empty: {args.run_dir}. "
            "Choose a fresh run directory to preserve previous artifacts."
        )
    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "config.json").write_text(
        json.dumps(
            {
                "stage1_checkpoint": str(args.stage1_checkpoint),
                "stage1_global_step": stage1_global_step,
                "model": config.to_dict(),
                "training": vars(args),
                "method": {
                    "stage2": (
                        "fixed orthonormal Haar DWT over sequence positions; "
                        "independent EMA vector quantization per coefficient band; "
                        "inverse DWT reconstruction; no NCM residual subtraction"
                    ),
                    "coefficient_order": [
                        "A_L",
                        *[f"D_{level}" for level in range(args.wavelet_levels, 0, -1)],
                    ],
                    "prefix_training": (
                        "uniform coarse-to-fine coefficient-band prefixes"
                        if args.prefix_sampling == "uniform"
                        else "all coefficient bands on every update"
                    ),
                    "gaussian_final_weight": args.gaussian_final_weight,
                },
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        ) + "\n",
        encoding="utf-8",
    )

    print(
        f"device={device}; BF16={amp_enabled}; context={config.context_length}; "
        f"embed={config.embed_dim}; Haar levels={args.wavelet_levels}; "
        f"bands={model.num_bands}; codebook={args.codebook_size} per band"
    )
    print(
        f"effective batch={args.batch_size * args.grad_accum_steps}; "
        f"steps={args.steps}; schedule_steps={args.schedule_steps}; "
        f"commitment_cost={model.commitment_cost}; prefix sampling={args.prefix_sampling}"
    )
    print("Initializing independent wavelet codebooks from Stage-1 encoder features...")
    initialize_wavelet_codebooks(
        model, train_loader, device, amp_enabled,
        args.kmeans_init_batches, args.kmeans_max_vectors, args.kmeans_iters,
    )
    best = train_stage2(
        model, train_loader, validation_loader,
        args=args, device=device, amp_enabled=amp_enabled,
        data_metadata=data_metadata,
    )
    print(
        "Wavelet Stage 2 complete. "
        f"best final CE={best['val_final_ce']:.6f}; "
        f"token accuracy={best['val_final_token_accuracy']:.4%}; "
        f"sequence accuracy={best['val_final_sequence_accuracy']:.4%}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
