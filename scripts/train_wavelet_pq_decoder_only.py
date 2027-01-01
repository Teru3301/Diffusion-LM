#!/usr/bin/env python3
"""Train only the Stage-1 decoder on fixed product-quantized Haar coefficients."""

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
from cdlm.ncm_tokenizer.wavelet_pq import WaveletProductQuantizedAutoencoder
from scripts.train_ncm_tokenizer import (
    TokenChunkDataset,
    autocast_context,
    choose_device,
    reconstruction_loss,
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
    parser.add_argument("--run-dir", type=Path, default=Path("runs/wavelet-pq-decoder-only"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--schedule-steps", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--min-learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--log-steps", type=int, default=100)
    parser.add_argument("--wavelet-levels", type=int, default=3)
    parser.add_argument("--num-subspaces", type=int, default=8)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--kmeans-init-batches", type=int, default=512)
    parser.add_argument("--kmeans-max-vectors", type=int, default=16384)
    parser.add_argument("--kmeans-iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.schedule_steps is None:
        args.schedule_steps = args.steps
    positive = {
        "batch-size": args.batch_size,
        "grad-accum-steps": args.grad_accum_steps,
        "steps": args.steps,
        "schedule-steps": args.schedule_steps,
        "eval-steps": args.eval_steps,
        "log-steps": args.log_steps,
        "wavelet-levels": args.wavelet_levels,
        "num-subspaces": args.num_subspaces,
        "codebook-size": args.codebook_size,
        "kmeans-init-batches": args.kmeans_init_batches,
        "kmeans-max-vectors": args.kmeans_max_vectors,
        "kmeans-iters": args.kmeans_iters,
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
        parser.error("weight-decay must be non-negative and max-grad-norm positive")
    if args.kmeans_max_vectors < args.codebook_size:
        parser.error("--kmeans-max-vectors must be at least --codebook-size")
    if args.batch_size * args.kmeans_init_batches < args.codebook_size:
        parser.error(
            "--batch-size * --kmeans-init-batches must provide at least "
            "--codebook-size vectors per product subspace"
        )
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def learning_rate_scale(
    step: int, *, total_steps: int, warmup_steps: int, min_ratio: float
) -> float:
    if warmup_steps and step < warmup_steps:
        return max(1e-8, float(step + 1) / warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def write_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


@torch.inference_mode()
def initialize_product_codebooks(
    model: WaveletProductQuantizedAutoencoder,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    max_batches: int,
    max_vectors: int,
    iterations: int,
) -> list[int]:
    """K-means calibrate every band/subspace independently on Stage-1 train features."""
    model.encoder.eval()
    for band in model.band_quantizers:
        band.eval()
    batches_to_use = min(max_batches, len(loader))
    if batches_to_use <= 0:
        raise RuntimeError("Training loader has no batches for K-means calibration")
    per_batch_budget = max(1, math.ceil(max_vectors / batches_to_use))
    samples_by_band: list[list[torch.Tensor]] = [[] for _ in range(model.num_bands)]

    for batch_index, input_ids in enumerate(loader):
        if batch_index >= batches_to_use:
            break
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = input_ids.ne(model.config.pad_token_id)
        with autocast_context(device, amp_enabled):
            features = model.encoder(input_ids, ~attention_mask)
        coefficients, masks = model.wavelet.analyze(features.float(), attention_mask)
        for band_index, (values, valid) in enumerate(zip(coefficients, masks)):
            vectors = values[valid]
            if vectors.shape[0] > per_batch_budget:
                selection = torch.randperm(vectors.shape[0], device=device)[:per_batch_budget]
                vectors = vectors[selection]
            if vectors.numel():
                samples_by_band[band_index].append(
                    vectors.detach().to(device="cpu", dtype=torch.float32)
                )

    sample_counts: list[int] = []
    subspace_dim = model.config.embed_dim // model.num_subspaces
    for band_index, (parts, band_quantizer) in enumerate(
        zip(samples_by_band, model.band_quantizers), start=1
    ):
        if not parts:
            raise RuntimeError(f"No valid calibration vectors for band {band_index}")
        samples = torch.cat(parts, dim=0)
        if samples.shape[0] > max_vectors:
            samples = samples[torch.randperm(samples.shape[0])[:max_vectors]]
        if samples.shape[0] < model.codebook_size:
            raise RuntimeError(
                f"Band {band_index} yielded {samples.shape[0]} calibration vectors, "
                f"but each product codebook needs {model.codebook_size}."
            )
        samples = samples.to(device=device, dtype=torch.float32)
        rms = samples.square().mean().sqrt().item()
        for subspace_index, codebook in enumerate(band_quantizer.codebooks):
            start = subspace_index * subspace_dim
            subspace_samples = samples[:, start : start + subspace_dim].contiguous()
            codebook.initialize_from_kmeans(
                subspace_samples, iterations=iterations
            )
        sample_counts.append(int(samples.shape[0]))
        print(
            f"K-means band {band_index}/{model.num_bands}: "
            f"{samples.shape[0]:,} vectors shared across "
            f"{model.num_subspaces} subspaces; rms={rms:.5f}"
        )
    return sample_counts


def _accumulate_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    pad_token_id: int,
    accumulator: dict[str, float],
) -> None:
    valid_tokens = int(valid_mask.sum().item())
    nonempty = valid_mask.any(dim=1)
    predictions = logits.argmax(dim=-1)
    loss = reconstruction_loss(logits, targets, pad_token_id)
    exact = (predictions.eq(targets) | ~valid_mask).all(dim=1) & nonempty
    accumulator["ce_sum"] += float(loss.item()) * valid_tokens
    accumulator["correct"] += float(
        (predictions.eq(targets) & valid_mask).sum().item()
    )
    accumulator["exact"] += float(exact.sum().item())


def _finalize_logits(
    accumulator: dict[str, float], total_tokens: int, total_sequences: int
) -> dict[str, float]:
    return {
        "ce": accumulator["ce_sum"] / max(1, total_tokens),
        "token_accuracy": accumulator["correct"] / max(1, total_tokens),
        "sequence_accuracy": accumulator["exact"] / max(1, total_sequences),
    }


@torch.inference_mode()
def evaluate(
    model: WaveletProductQuantizedAutoencoder,
    loader: DataLoader,
    *,
    device: torch.device,
    amp_enabled: bool,
    max_batches: int,
) -> dict[str, Any]:
    model.encoder.eval()
    model.decoder.eval()
    for band in model.band_quantizers:
        band.eval()

    baseline = {"ce_sum": 0.0, "correct": 0.0, "exact": 0.0}
    prefix_sums = [
        {"ce_sum": 0.0, "correct": 0.0, "exact": 0.0}
        for _ in range(model.num_bands)
    ]
    code_counts = [
        [
            torch.zeros(model.codebook_size, dtype=torch.long, device=device)
            for _ in range(model.num_subspaces)
        ]
        for _ in range(model.num_bands)
    ]
    band_error_sq = [0.0] * model.num_bands
    band_value_sq = [0.0] * model.num_bands
    band_scalar_count = [0] * model.num_bands
    total_tokens = 0
    total_sequences = 0
    batches_seen = 0

    for batch_index, input_ids in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = input_ids.ne(model.config.pad_token_id)
        if not bool(attention_mask.any()):
            continue
        padding_mask = ~attention_mask
        with autocast_context(device, amp_enabled):
            features = model.encoder(input_ids, padding_mask)
            baseline_logits = model.decoder(features, padding_mask)
        coefficients, masks = model.wavelet.analyze(features.float(), attention_mask)
        quantized, indices, _ = model.quantize_coefficients(coefficients, masks)

        valid_tokens = int(attention_mask.sum().item())
        total_tokens += valid_tokens
        total_sequences += int(attention_mask.any(dim=1).sum().item())
        batches_seen += 1
        _accumulate_logits(
            baseline_logits, input_ids, attention_mask,
            model.config.pad_token_id, baseline
        )

        for band_index, (values, valid, quantized_values, band_ids) in enumerate(
            zip(coefficients, masks, quantized, indices)
        ):
            error = values[valid] - quantized_values[valid]
            band_error_sq[band_index] += float(error.square().sum().item())
            band_value_sq[band_index] += float(values[valid].square().sum().item())
            band_scalar_count[band_index] += int(values[valid].numel())
            for subspace_index in range(model.num_subspaces):
                ids = band_ids[:, :, subspace_index][valid]
                code_counts[band_index][subspace_index] += torch.bincount(
                    ids, minlength=model.codebook_size
                )

        for depth in range(1, model.num_bands + 1):
            latent = model.wavelet.synthesize(quantized, num_bands=depth)
            with autocast_context(device, amp_enabled):
                logits = model.decoder(latent, padding_mask)
            _accumulate_logits(
                logits, input_ids, attention_mask,
                model.config.pad_token_id, prefix_sums[depth - 1]
            )

    if batches_seen == 0 or total_tokens == 0 or total_sequences == 0:
        raise RuntimeError("Validation loader yielded no non-padding tokens")

    prefixes = [
        {
            "depth": depth,
            **_finalize_logits(prefix_sums[depth - 1], total_tokens, total_sequences),
        }
        for depth in range(1, model.num_bands + 1)
    ]
    bands: list[dict[str, Any]] = []
    for band_index, counts_by_subspace in enumerate(code_counts):
        usage: list[dict[str, float]] = []
        for counts in counts_by_subspace:
            probabilities = counts.float() / counts.sum().clamp_min(1)
            positive = probabilities > 0
            perplexity = torch.exp(
                -(probabilities[positive] * probabilities[positive].log()).sum()
            ) if bool(positive.any()) else torch.zeros((), device=device)
            usage.append({
                "used": float((counts > 0).sum().item()),
                "utilization": float((counts > 0).float().mean().item()),
                "perplexity": float(perplexity.item()),
            })
        scalar_count = max(1, band_scalar_count[band_index])
        value_mse = band_value_sq[band_index] / scalar_count
        error_mse = band_error_sq[band_index] / scalar_count
        bands.append({
            "index": band_index + 1,
            "quantization_rmse": math.sqrt(error_mse),
            "relative_quantization_rmse": math.sqrt(
                error_mse / max(value_mse, 1e-12)
            ),
            "mean_subspace_perplexity": sum(x["perplexity"] for x in usage) / len(usage),
            "mean_subspace_utilization": sum(x["utilization"] for x in usage) / len(usage),
            "subspaces": usage,
        })

    return {
        "evaluation_batches": batches_seen,
        "evaluation_tokens": total_tokens,
        "evaluation_sequences": total_sequences,
        "bits_per_sequence": model.bits_per_sequence,
        "continuous_latent_control": _finalize_logits(
            baseline, total_tokens, total_sequences
        ),
        "prefixes": prefixes,
        "bands": bands,
    }


def save_checkpoint(
    path: Path,
    *,
    model: WaveletProductQuantizedAutoencoder,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    best_ce: float,
    best_metrics: dict[str, Any],
    data_metadata: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    safe_training_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    torch.save(
        {
            "stage": "wavelet_product_quantized_decoder_adaptation",
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config": model.config.to_dict(),
            "wavelet_product_quantization": {
                "family": "orthonormal_haar_dwt",
                "levels": model.wavelet.levels,
                "num_bands": model.num_bands,
                "num_subspaces_per_band": model.num_subspaces,
                "subspace_dim": model.config.embed_dim // model.num_subspaces,
                "codebook_size_per_subspace": model.codebook_size,
                "bits_per_sequence": model.bits_per_sequence,
                "decoder_only_training": True,
                "encoder_and_codebooks_frozen": True,
                "prefix_objective": "mean_cross_entropy_over_all_coarse_to_fine_prefixes",
            },
            "global_step": int(step),
            "best_validation_ce": float(best_ce),
            "best_validation_metrics": best_metrics,
            "seed": int(args.seed),
            "stage1_checkpoint": str(args.stage1_checkpoint),
            "data_metadata": data_metadata,
            "training_args": safe_training_args,
        },
        temporary,
    )
    temporary.replace(path)


def train(
    model: WaveletProductQuantizedAutoencoder,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    *,
    args: argparse.Namespace,
    device: torch.device,
    amp_enabled: bool,
    data_metadata: dict[str, Any],
) -> dict[str, Any]:
    trainable = list(model.decoder.parameters())
    if not trainable:
        raise RuntimeError("Stage-1 decoder has no trainable parameters")
    optimizer = torch.optim.AdamW(
        trainable, lr=args.learning_rate, weight_decay=args.weight_decay
    )
    min_ratio = args.min_learning_rate / args.learning_rate
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: learning_rate_scale(
            step,
            total_steps=args.schedule_steps,
            warmup_steps=args.warmup_steps,
            min_ratio=min_ratio,
        ),
    )
    iterator = iter(train_loader)
    metrics_path = args.run_dir / "stage2" / "metrics.jsonl"
    checkpoint_dir = args.run_dir / "stage2" / "checkpoints"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    best_score = math.inf
    best_metrics: dict[str, Any] = {}

    model.encoder.eval()
    for band in model.band_quantizers:
        band.eval()

    # Record and preserve the true zero-step PQ baseline before changing Decoder.
    initial = evaluate(
        model,
        validation_loader,
        device=device,
        amp_enabled=amp_enabled,
        max_batches=args.eval_batches,
    )
    initial["mean_prefix_ce"] = sum(
        item["ce"] for item in initial["prefixes"]
    ) / model.num_bands
    write_jsonl(
        metrics_path,
        {"event": "validation", "global_step": 0, **initial},
    )
    initial_prefix_text = " ".join(
        f"p{i + 1}={item['ce']:.3f}/{item['token_accuracy']:.1%}"
        for i, item in enumerate(initial["prefixes"])
    )
    print(
        f"[wavelet PQ decoder-only] step 0/{args.steps} "
        f"final_ce={initial['prefixes'][-1]['ce']:.5f} "
        f"final_acc={initial['prefixes'][-1]['token_accuracy']:.2%} "
        f"mean_prefix_ce={initial['mean_prefix_ce']:.5f}; {initial_prefix_text}"
    )
    best_score = initial["mean_prefix_ce"]
    best_metrics = dict(initial)
    save_checkpoint(
        checkpoint_dir / "best.pt",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        step=0,
        best_ce=best_score,
        best_metrics=best_metrics,
        data_metadata=data_metadata,
        args=args,
    )

    for step in range(1, args.steps + 1):
        model.decoder.train()
        optimizer.zero_grad(set_to_none=True)
        train_prefix_ce = [0.0] * model.num_bands
        micro_tokens = 0

        for _ in range(args.grad_accum_steps):
            try:
                input_ids = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                input_ids = next(iterator)
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = input_ids.ne(model.config.pad_token_id)
            padding_mask = ~attention_mask

            with torch.no_grad():
                with autocast_context(device, amp_enabled):
                    features = model.encoder(input_ids, padding_mask)
                coefficients, masks = model.wavelet.analyze(
                    features.float(), attention_mask
                )
                quantized, _, _ = model.quantize_coefficients(coefficients, masks)

            micro_tokens += int(attention_mask.sum().item())
            for depth in range(1, model.num_bands + 1):
                latent = model.wavelet.synthesize(quantized, num_bands=depth)
                with autocast_context(device, amp_enabled):
                    logits = model.decoder(latent, padding_mask)
                    loss = reconstruction_loss(
                        logits, input_ids, model.config.pad_token_id
                    )
                (loss / (model.num_bands * args.grad_accum_steps)).backward()
                train_prefix_ce[depth - 1] += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
        optimizer.step()
        scheduler.step()

        if step % args.log_steps == 0 or step == 1:
            write_jsonl(
                metrics_path,
                {
                    "event": "train",
                    "global_step": step,
                    "prefix_ce": [
                        value / args.grad_accum_steps for value in train_prefix_ce
                    ],
                    "mean_prefix_ce": sum(train_prefix_ce) / (
                        args.grad_accum_steps * model.num_bands
                    ),
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "valid_tokens": micro_tokens,
                    "trainable_parameter_count": sum(p.numel() for p in trainable),
                },
            )

        if step % args.eval_steps == 0 or step == args.steps:
            metrics = evaluate(
                model,
                validation_loader,
                device=device,
                amp_enabled=amp_enabled,
                max_batches=args.eval_batches,
            )
            metrics["mean_prefix_ce"] = sum(
                item["ce"] for item in metrics["prefixes"]
            ) / model.num_bands
            write_jsonl(
                metrics_path,
                {"event": "validation", "global_step": step, **metrics},
            )
            prefix_text = " ".join(
                f"p{i + 1}={item['ce']:.3f}/{item['token_accuracy']:.1%}"
                for i, item in enumerate(metrics["prefixes"])
            )
            print(
                f"[wavelet PQ decoder-only] step {step}/{args.steps} "
                f"final_ce={metrics['prefixes'][-1]['ce']:.5f} "
                f"final_acc={metrics['prefixes'][-1]['token_accuracy']:.2%} "
                f"mean_prefix_ce={metrics['mean_prefix_ce']:.5f}; {prefix_text}"
            )

            if metrics["mean_prefix_ce"] < best_score:
                best_score = metrics["mean_prefix_ce"]
                best_metrics = dict(metrics)
                save_checkpoint(
                    checkpoint_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    best_ce=best_score,
                    best_metrics=best_metrics,
                    data_metadata=data_metadata,
                    args=args,
                )
            save_checkpoint(
                checkpoint_dir / "latest.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=step,
                best_ce=best_score,
                best_metrics=best_metrics,
                data_metadata=data_metadata,
                args=args,
            )

    return best_metrics


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    args.stage1_checkpoint = args.stage1_checkpoint.expanduser()
    if not args.stage1_checkpoint.is_file():
        raise SystemExit(f"Stage-1 checkpoint not found: {args.stage1_checkpoint}")
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise SystemExit(
            f"Run directory is not empty: {args.run_dir}. "
            "Choose a fresh --run-dir to preserve previous results."
        )

    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise SystemExit(f"Missing {metadata_path}; prepare the dataset first.")
    data_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(
        args.stage1_checkpoint, map_location="cpu", weights_only=True
    )
    if checkpoint.get("stage") != "continuous":
        raise SystemExit("Expected a Stage-1 checkpoint with stage='continuous'.")
    if not all(key in checkpoint for key in ("config", "encoder", "decoder")):
        raise SystemExit("Stage-1 checkpoint must contain config, encoder, and decoder.")
    if checkpoint.get("data_metadata") not in (None, data_metadata):
        raise SystemExit("Stage-1 checkpoint dataset metadata differs from data-dir.")

    config = NCMTokenizerConfig.from_dict(checkpoint["config"])
    sequence_length = int(data_metadata["sequence_length"])
    if sequence_length != config.context_length:
        raise SystemExit("Dataset sequence length differs from Stage-1 checkpoint.")
    if int(data_metadata["vocab_size"]) != config.vocab_size:
        raise SystemExit("Dataset vocabulary size differs from Stage-1 checkpoint.")
    pad_id = int(data_metadata["token_ids"]["[PAD]"])
    if pad_id != config.pad_token_id:
        raise SystemExit("Dataset PAD token differs from Stage-1 checkpoint.")
    if config.embed_dim % args.num_subspaces:
        raise SystemExit(
            f"embed_dim={config.embed_dim} must be divisible by "
            f"num_subspaces={args.num_subspaces}."
        )
    if sequence_length % (1 << args.wavelet_levels):
        raise SystemExit("Sequence length must be divisible by 2**wavelet-levels.")

    device = choose_device(args.device)
    amp_enabled = args.amp == "bf16" and device.type == "cuda"
    if amp_enabled and not torch.cuda.is_bf16_supported():
        raise SystemExit("BF16 was requested, but this CUDA device does not support BF16.")
    if args.amp == "bf16" and device.type != "cuda":
        print("BF16 autocast is CUDA-only; continuing without autocast.")

    model = WaveletProductQuantizedAutoencoder(
        config,
        wavelet_levels=args.wavelet_levels,
        num_subspaces=args.num_subspaces,
        codebook_size=args.codebook_size,
        restart_threshold=0.0,
    ).to(device)
    model.encoder.load_state_dict(checkpoint["encoder"], strict=True)
    model.decoder.load_state_dict(checkpoint["decoder"], strict=True)
    del checkpoint

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.decoder.parameters():
        parameter.requires_grad_(True)

    train_dataset = TokenChunkDataset(args.data_dir / "train.bin", sequence_length)
    validation_dataset = TokenChunkDataset(
        args.data_dir / "validation.bin", sequence_length
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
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

    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "config.json").write_text(
        json.dumps(
            {
                "stage1_checkpoint": str(args.stage1_checkpoint),
                "model": config.to_dict(),
                "training": vars(args),
                "method": {
                    "wavelet": "fixed orthonormal Haar DWT",
                    "quantization": "product quantization, independent subspaces per band",
                    "trainable": "Stage-1 decoder only",
                    "frozen": "Stage-1 encoder and all product codebooks",
                    "prefix_objective": "mean CE over all four prefixes on every batch",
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
        f"bands={args.wavelet_levels + 1}"
    )
    print(
        f"product quantization: {args.num_subspaces} subspaces x "
        f"{args.codebook_size} codes x {config.embed_dim // args.num_subspaces} dims; "
        f"bitrate={model.bits_per_sequence} bits/sequence"
    )
    print(
        f"decoder-only adaptation: steps={args.steps}; "
        f"schedule_steps={args.schedule_steps}; lr={args.learning_rate}; "
        f"all {model.num_bands} prefixes supervised each batch"
    )
    print("Calibrating frozen product codebooks from Stage-1 train features...")
    calibration_counts = initialize_product_codebooks(
        model,
        train_loader,
        device,
        amp_enabled,
        args.kmeans_init_batches,
        args.kmeans_max_vectors,
        args.kmeans_iters,
    )
    model.encoder.eval()
    for band in model.band_quantizers:
        band.eval()
    print("Training only the Stage-1 decoder; encoder and product codebooks stay frozen.")
    print("Calibration vectors per band:", calibration_counts)

    best = train(
        model,
        train_loader,
        validation_loader,
        args=args,
        device=device,
        amp_enabled=amp_enabled,
        data_metadata=data_metadata,
    )
    print(
        "Wavelet PQ decoder-only adaptation complete. "
        f"best final CE={best['prefixes'][-1]['ce']:.6f}; "
        f"token accuracy={best['prefixes'][-1]['token_accuracy']:.4%}; "
        f"mean-prefix CE={best['mean_prefix_ce']:.6f}."
    )
    print(f"Best checkpoint: {args.run_dir / 'stage2' / 'checkpoints' / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
