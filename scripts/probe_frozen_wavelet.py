#!/usr/bin/env python3
"""Fast frozen Wavelet probe: K-means codebooks, no gradient training.

The Stage-1 encoder and decoder remain frozen. Each Haar coefficient band gets
an independent K-means-initialized codebook, then validation measures the
unquantized Stage-1 baseline and every quantized coarse-to-fine prefix.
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
from cdlm.ncm_tokenizer.wavelet import WaveletQuantizedAutoencoder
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
    parser.add_argument("--output", type=Path, default=Path("runs/frozen-wavelet-probe-1024/metrics.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wavelet-levels", type=int, default=3)
    parser.add_argument("--codebook-size", type=int, default=1024)
    parser.add_argument("--kmeans-init-batches", type=int, default=128)
    parser.add_argument("--kmeans-max-vectors", type=int, default=2048)
    parser.add_argument("--kmeans-iters", type=int, default=10)
    parser.add_argument(
        "--eval-batches",
        type=int,
        default=32,
        help="Validation batches; 0 evaluates the full validation split.",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    positive = {
        "batch-size": args.batch_size,
        "wavelet-levels": args.wavelet_levels,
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
    if args.kmeans_max_vectors < args.codebook_size:
        parser.error("--kmeans-max-vectors must be at least --codebook-size")
    if args.batch_size * args.kmeans_init_batches < args.codebook_size:
        parser.error(
            "--batch-size * --kmeans-init-batches must provide at least "
            "--codebook-size calibration vectors for the coarsest band"
        )
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def initialize_codebooks(
    model: WaveletQuantizedAutoencoder,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    max_batches: int,
    max_vectors: int,
    iterations: int,
) -> list[int]:
    """K-means calibrate codebooks from frozen Stage-1 train features."""
    model.eval()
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
    for band_index, (parts, codebook) in enumerate(
        zip(samples_by_band, model.codebooks), start=1
    ):
        if not parts:
            raise RuntimeError(f"No valid calibration vectors for band {band_index}")
        samples = torch.cat(parts, dim=0)
        if samples.shape[0] > max_vectors:
            selection = torch.randperm(samples.shape[0])[:max_vectors]
            samples = samples[selection]
        if samples.shape[0] < codebook.codebook_size:
            raise RuntimeError(
                f"Band {band_index} yielded {samples.shape[0]} calibration vectors, "
                f"but codebook_size={codebook.codebook_size}. Increase calibration "
                "batches/vectors or reduce codebook size."
            )
        codebook.initialize_from_kmeans(
            samples.to(device=device, dtype=torch.float32),
            iterations=iterations,
        )
        sample_counts.append(int(samples.shape[0]))
        print(
            f"K-means band {band_index}/{model.num_bands}: "
            f"{samples.shape[0]:,} vectors; "
            f"rms={samples.square().mean().sqrt().item():.5f}"
        )
    return sample_counts


def update_logits_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    attention_mask: torch.Tensor,
    pad_token_id: int,
    sums: dict[str, float],
    key: str,
) -> None:
    valid_tokens = int(attention_mask.sum().item())
    nonempty = attention_mask.any(dim=1)
    predictions = logits.argmax(dim=-1)
    loss = reconstruction_loss(logits, targets, pad_token_id)
    exact = (predictions.eq(targets) | ~attention_mask).all(dim=1) & nonempty
    sums[f"{key}_ce_sum"] += float(loss.item()) * valid_tokens
    sums[f"{key}_correct"] += float(
        (predictions.eq(targets) & attention_mask).sum().item()
    )
    sums[f"{key}_exact"] += float(exact.sum().item())
    sums["tokens"] += valid_tokens
    sums["sequences"] += int(nonempty.sum().item())


def code_usage_metrics(counts: torch.Tensor, codebook_size: int) -> dict[str, float]:
    used = counts > 0
    probabilities = counts.float() / counts.sum().clamp_min(1)
    positive = probabilities > 0
    perplexity = torch.exp(
        -(probabilities[positive] * probabilities[positive].log()).sum()
    ) if bool(positive.any()) else counts.new_zeros((), dtype=torch.float32)
    return {
        "used": float(used.sum().item()),
        "utilization": float(used.sum().item()) / codebook_size,
        "perplexity": float(perplexity.item()),
    }


@torch.inference_mode()
def evaluate(
    model: WaveletQuantizedAutoencoder,
    loader: DataLoader,
    *,
    device: torch.device,
    amp_enabled: bool,
    max_batches: int,
) -> dict[str, Any]:
    model.eval()
    sums: dict[str, float] = {"tokens": 0.0, "sequences": 0.0}
    prefix_sums = [
        {"ce_sum": 0.0, "correct": 0.0, "exact": 0.0}
        for _ in range(model.num_bands)
    ]
    baseline_sums = {"ce_sum": 0.0, "correct": 0.0, "exact": 0.0}
    code_counts = [
        torch.zeros(book.codebook_size, dtype=torch.long, device=device)
        for book in model.codebooks
    ]
    band_error_sq = [0.0] * model.num_bands
    band_value_sq = [0.0] * model.num_bands
    band_scalar_count = [0] * model.num_bands
    roundtrip_error_sq = 0.0
    roundtrip_scalar_count = 0
    batches_seen = 0
    total_tokens = 0
    total_sequences = 0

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
        roundtrip = model.wavelet.synthesize(coefficients)

        roundtrip_error_sq += float(
            (roundtrip - features.float()).square().sum().item()
        )
        roundtrip_scalar_count += int(features.numel())

        quantized_bands: list[torch.Tensor] = []
        valid_tokens = int(attention_mask.sum().item())
        nonempty = attention_mask.any(dim=1)
        total_tokens += valid_tokens
        total_sequences += int(nonempty.sum().item())
        batches_seen += 1
        update_logits_metrics(
            baseline_logits, input_ids, attention_mask,
            model.config.pad_token_id, baseline_sums, "baseline"
        )

        for band_index, (values, valid, codebook, counts) in enumerate(
            zip(coefficients, masks, model.codebooks, code_counts)
        ):
            quantized, ids, _ = codebook(values, valid_mask=valid)
            quantized = quantized.masked_fill(~valid.unsqueeze(-1), 0.0)
            valid_values = values[valid]
            valid_quantized = quantized[valid]
            error = valid_values - valid_quantized
            band_error_sq[band_index] += float(error.square().sum().item())
            band_value_sq[band_index] += float(valid_values.square().sum().item())
            band_scalar_count[band_index] += int(valid_values.numel())
            counts += torch.bincount(
                ids[valid], minlength=codebook.codebook_size
            )
            quantized_bands.append(quantized)

        for depth in range(1, model.num_bands + 1):
            latent = model.wavelet.synthesize(
                tuple(quantized_bands), num_bands=depth
            )
            with autocast_context(device, amp_enabled):
                logits = model.decoder(latent, padding_mask)
            update_logits_metrics(
                logits, input_ids, attention_mask,
                model.config.pad_token_id, prefix_sums[depth - 1], "prefix"
            )

    if batches_seen == 0 or total_tokens == 0 or total_sequences == 0:
        raise RuntimeError("Validation loader yielded no non-padding tokens")

    def finalize(metric_sums: dict[str, float], key: str) -> dict[str, float]:
        return {
            "ce": metric_sums[f"{key}_ce_sum"] / total_tokens,
            "token_accuracy": metric_sums[f"{key}_correct"] / total_tokens,
            "sequence_accuracy": metric_sums[f"{key}_exact"] / total_sequences,
        }

    result: dict[str, Any] = {
        "evaluation_batches": batches_seen,
        "evaluation_tokens": total_tokens,
        "evaluation_sequences": total_sequences,
        "baseline_unquantized": finalize(baseline_sums, "baseline"),
        "haar_roundtrip_rmse": math.sqrt(
            roundtrip_error_sq / max(1, roundtrip_scalar_count)
        ),
        "prefixes": [],
        "bands": [],
    }
    for depth, metric_sums in enumerate(prefix_sums, start=1):
        result["prefixes"].append({
            "depth": depth,
            "band_prefix": ["A3", "A3+D3", "A3+D3+D2", "A3+D3+D2+D1"][
                depth - 1
            ] if model.num_bands == 4 else f"first_{depth}_bands",
            **finalize(metric_sums, "prefix"),
        })
    for band_index, (counts, book) in enumerate(
        zip(code_counts, model.codebooks), start=1
    ):
        usage = code_usage_metrics(counts, book.codebook_size)
        mse = band_error_sq[band_index - 1] / max(1, band_scalar_count[band_index - 1])
        value_mse = band_value_sq[band_index - 1] / max(
            1, band_scalar_count[band_index - 1]
        )
        result["bands"].append({
            "index": band_index,
            "coefficient_rms": math.sqrt(value_mse),
            "quantization_rmse": math.sqrt(mse),
            "relative_quantization_rmse": math.sqrt(mse / max(value_mse, 1e-12)),
            "codebook_used": usage["used"],
            "codebook_utilization": usage["utilization"],
            "codebook_perplexity": usage["perplexity"],
        })
    return result


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    args.stage1_checkpoint = args.stage1_checkpoint.expanduser()
    if not args.stage1_checkpoint.is_file():
        raise SystemExit(f"Stage-1 checkpoint not found: {args.stage1_checkpoint}")
    if args.output.exists():
        raise SystemExit(
            f"Output already exists: {args.output}. Choose a fresh --output path."
        )

    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise SystemExit(f"Missing {metadata_path}; prepare the NCM dataset first.")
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
    if sequence_length % (1 << args.wavelet_levels):
        raise SystemExit("Sequence length must be divisible by 2**wavelet-levels.")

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
        restart_threshold=0.0,
    ).to(device)
    model.encoder.load_state_dict(checkpoint["encoder"], strict=True)
    model.decoder.load_state_dict(checkpoint["decoder"], strict=True)
    del checkpoint
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()

    train_dataset = TokenChunkDataset(args.data_dir / "train.bin", sequence_length)
    validation_dataset = TokenChunkDataset(
        args.data_dir / "validation.bin", sequence_length
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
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

    print(
        f"device={device}; BF16={amp_enabled}; context={config.context_length}; "
        f"embed={config.embed_dim}; Haar levels={args.wavelet_levels}; "
        f"bands={model.num_bands}; codebook={args.codebook_size} per band"
    )
    print("Stage-1 encoder/decoder are frozen; no optimizer or gradient training.")
    print("Calibrating independent codebooks on the training split...")
    calibration_counts = initialize_codebooks(
        model,
        train_loader,
        device,
        amp_enabled,
        args.kmeans_init_batches,
        args.kmeans_max_vectors,
        args.kmeans_iters,
    )
    print("Evaluating unquantized baseline and all quantized prefixes...")
    metrics = evaluate(
        model,
        validation_loader,
        device=device,
        amp_enabled=amp_enabled,
        max_batches=args.eval_batches,
    )
    payload = {
        "experiment": "frozen_haar_wavelet_kmeans_probe",
        "seed": args.seed,
        "stage1_checkpoint": str(args.stage1_checkpoint),
        "data_dir": str(args.data_dir),
        "codebook_size_per_band": args.codebook_size,
        "wavelet_levels": args.wavelet_levels,
        "kmeans_calibration_vectors_per_band": calibration_counts,
        "kmeans_init_batches_requested": args.kmeans_init_batches,
        "kmeans_max_vectors": args.kmeans_max_vectors,
        "amp": "bf16" if amp_enabled else "none",
        "training": False,
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    baseline = metrics["baseline_unquantized"]
    print(
        f"baseline: CE={baseline['ce']:.5f}; "
        f"token_acc={baseline['token_accuracy']:.2%}"
    )
    for item in metrics["prefixes"]:
        print(
            f"prefix {item['depth']}: CE={item['ce']:.5f}; "
            f"token_acc={item['token_accuracy']:.2%}; "
            f"sequence_acc={item['sequence_accuracy']:.2%}"
        )
    print("Per-band codebook diagnostics:")
    for item in metrics["bands"]:
        print(
            f"band {item['index']}: coeff_rms={item['coefficient_rms']:.5f}; "
            f"q_rmse={item['quantization_rmse']:.5f}; "
            f"relative_rmse={item['relative_quantization_rmse']:.3f}; "
            f"used={int(item['codebook_used'])}/{args.codebook_size}; "
            f"perplexity={item['codebook_perplexity']:.1f}"
        )
    print(f"Haar round-trip RMSE={metrics['haar_roundtrip_rmse']:.8f}")
    print(f"Saved metrics: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
