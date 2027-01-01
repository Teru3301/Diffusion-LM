#!/usr/bin/env python3
"""Train one matched Fourier-axis product-quantization experiment."""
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
from cdlm.ncm_tokenizer.fourier import FOURIER_MODES, FourierTokenizer
from cdlm.ncm_tokenizer.gaussian import GaussianMomentAccumulator, gaussian_moment_regularizer
from scripts.train_ncm_tokenizer import TokenChunkDataset, autocast_context, choose_device, reconstruction_loss


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=FOURIER_MODES, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ncm-wikipedia-ru-128"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--schedule-steps", type=int, default=30000)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.999)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-steps", type=int, default=1000)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--log-steps", type=int, default=100)
    parser.add_argument("--num-subspaces", type=int, default=8)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--ema-decay", type=float, default=None)
    parser.add_argument("--ema-epsilon", type=float, default=None)
    parser.add_argument("--restart-threshold", type=float, default=None)
    parser.add_argument("--commitment-cost", type=float, default=None)
    parser.add_argument("--gaussian-final-weight", type=float, default=0.1)
    parser.add_argument("--gaussian-ramp-steps", type=int, default=2000)
    parser.add_argument("--kmeans-init-batches", type=int, default=512)
    parser.add_argument("--kmeans-max-vectors", type=int, default=8192)
    parser.add_argument("--kmeans-iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    positive = {
        "batch-size": args.batch_size, "grad-accum-steps": args.grad_accum_steps,
        "steps": args.steps, "schedule-steps": args.schedule_steps,
        "eval-steps": args.eval_steps, "log-steps": args.log_steps,
        "num-subspaces": args.num_subspaces, "codebook-size": args.codebook_size,
        "kmeans-init-batches": args.kmeans_init_batches,
        "kmeans-max-vectors": args.kmeans_max_vectors, "kmeans-iters": args.kmeans_iters,
    }
    for name, value in positive.items():
        if value <= 0:
            parser.error(f"--{name} must be positive")
    if min(args.num_workers, args.eval_batches, args.warmup_steps, args.gaussian_ramp_steps) < 0:
        parser.error("worker/evaluation/warmup limits must be non-negative")
    if args.learning_rate <= 0 or args.min_learning_rate < 0 or args.min_learning_rate >= args.learning_rate:
        parser.error("invalid learning-rate settings")
    if args.weight_decay < 0 or args.max_grad_norm <= 0:
        parser.error("invalid weight decay or gradient norm")
    if not 0 <= args.adam_beta1 < 1 or not 0 <= args.adam_beta2 < 1:
        parser.error("Adam betas must be in [0, 1)")
    if args.gaussian_final_weight < 0:
        parser.error("--gaussian-final-weight must be non-negative")
    if args.kmeans_max_vectors < args.codebook_size:
        parser.error("--kmeans-max-vectors must be >= --codebook-size")
    return args


def write_jsonl(path: Path, record: dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def safe_args(args):
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


@torch.inference_mode()
def initialize_codebooks(model, loader, *, device, amp_enabled, num_batches, max_vectors, kmeans_iters):
    model.eval()
    total_batches = min(num_batches, len(loader))
    if total_batches <= 0:
        raise RuntimeError("no calibration batches available")
    per_batch = max(1, math.ceil(max_vectors / total_batches))
    collected = [[] for _ in model.quantizer.codebooks]
    counts = [0 for _ in model.quantizer.codebooks]
    for batch_index, input_ids in enumerate(loader):
        if batch_index >= total_batches:
            break
        input_ids = input_ids.to(device, non_blocking=True)
        attention = input_ids.ne(model.config.pad_token_id)
        with autocast_context(device, amp_enabled):
            features = model.encoder(input_ids, ~attention)
        coefficients = model.transform(features)
        coefficient_mask = model.coefficient_valid_mask(attention).reshape(-1)
        chunks = coefficients.reshape(
            coefficients.shape[0], coefficients.shape[1],
            model.quantizer.num_subspaces, model.quantizer.subspace_dim,
        )
        for subspace in range(model.quantizer.num_subspaces):
            values = chunks[:, :, subspace, :].reshape(-1, model.quantizer.subspace_dim)
            values = values[coefficient_mask]
            take = min(per_batch, max_vectors - counts[subspace], values.shape[0])
            if take > 0:
                selected = torch.randperm(values.shape[0], device=values.device)[:take]
                collected[subspace].append(values[selected].float().cpu())
                counts[subspace] += take
    for subspace, codebook in enumerate(model.quantizer.codebooks):
        if counts[subspace] < codebook.codebook_size:
            raise RuntimeError(
                f"subspace {subspace}: {counts[subspace]} calibration vectors; "
                f"need {codebook.codebook_size}. Increase calibration batches/vectors."
            )
        codebook.initialize_from_kmeans(
            torch.cat(collected[subspace], dim=0).to(device),
            iterations=kmeans_iters,
        )
    return counts


@torch.inference_mode()
def evaluate(model, loader, *, device, pad_token_id, amp_enabled, max_batches=0):
    model.eval()
    weighted_ce = correct = valid_tokens = exact = valid_sequences = 0
    code_counts = [
        torch.zeros(model.quantizer.codebook_size, dtype=torch.float64, device=device)
        for _ in model.quantizer.codebooks
    ]
    error_sum = energy_sum = 0.0
    gaussian = GaussianMomentAccumulator(model.config.embed_dim)
    for batch_index, input_ids in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        input_ids = input_ids.to(device, non_blocking=True)
        attention = input_ids.ne(pad_token_id)
        count = int(attention.sum().item())
        if count == 0:
            continue
        with autocast_context(device, amp_enabled):
            output = model(input_ids, attention)
            loss = reconstruction_loss(output.logits, input_ids, pad_token_id)
        predictions = output.logits.argmax(dim=-1)
        correct += int((predictions.eq(input_ids) & attention).sum().item())
        weighted_ce += float(loss.item()) * count
        valid_tokens += count
        nonempty = attention.any(dim=1)
        exact += int(((predictions.eq(input_ids) | ~attention).all(dim=1) & nonempty).sum().item())
        valid_sequences += int(nonempty.sum().item())
        gaussian.update(output.z_hat, attention)
        mask = output.coefficient_mask
        for subspace in range(model.quantizer.num_subspaces):
            selected = output.indices[:, :, subspace][mask]
            if selected.numel():
                code_counts[subspace] += torch.bincount(
                    selected, minlength=model.quantizer.codebook_size
                ).to(torch.float64)
        diff = output.coefficients.float() - output.quantized_coefficients.float()
        expanded = mask.unsqueeze(-1).expand_as(diff)
        error_sum += float(diff.square().masked_select(expanded).sum().item())
        energy_sum += float(output.coefficients.float().square().masked_select(expanded).sum().item())
    if not valid_tokens:
        raise RuntimeError("validation split contains no non-padding tokens")
    subspaces = []
    for index, counts in enumerate(code_counts):
        probabilities = counts / counts.sum().clamp_min(1.0)
        positive = probabilities > 0
        perplexity = torch.exp(-(probabilities[positive] * probabilities[positive].log()).sum())
        subspaces.append({
            "subspace": index,
            "assignments": int(counts.sum().item()),
            "used_codes": int((counts > 0).sum().item()),
            "codebook_size": model.quantizer.codebook_size,
            "perplexity": float(perplexity.item()),
            "effective_utilization": float(perplexity.item() / model.quantizer.codebook_size),
        })
    bits = model.config.context_length * model.quantizer.num_subspaces * (model.quantizer.codebook_size - 1).bit_length()
    return {
        "val_ce": weighted_ce / valid_tokens,
        "val_token_accuracy": correct / valid_tokens,
        "val_sequence_accuracy": exact / max(valid_sequences, 1),
        "valid_tokens": valid_tokens,
        "evaluation_sequences": valid_sequences,
        "nominal_bits_per_sequence": bits,
        "quantization_relative_rmse": math.sqrt(error_sum / max(energy_sum, 1e-12)),
        "subspaces": subspaces,
        "gaussian": gaussian.compute(preserve_scale=False),
    }


def save_checkpoint(path, model, *, step, best_ce, args, data_metadata, stage1_checkpoint, stage1_step):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "fourier_quantized",
        "model": model.state_dict(),
        "config": model.config.to_dict(),
        "mode": model.mode,
        "quantizer": {
            "num_subspaces": model.quantizer.num_subspaces,
            "codebook_size": model.quantizer.codebook_size,
            "ema_decay": model.quantizer.codebooks[0].decay,
            "ema_epsilon": model.quantizer.codebooks[0].epsilon,
            "restart_threshold": model.quantizer.codebooks[0].restart_threshold,
        },
        "global_step": int(step),
        "best_validation_ce": float(best_ce),
        "stage1_checkpoint": str(stage1_checkpoint),
        "stage1_global_step": int(stage1_step),
        "seed": args.seed,
        "training_args": safe_args(args),
        "data_metadata": data_metadata,
        "representation": {
            "transform": "orthonormal real Fourier basis",
            "axes": model.mode,
            "basis_order": "DC, cosine/sine pairs, Nyquist",
            "nominal_bits_per_sequence": (
                model.config.context_length * model.quantizer.num_subspaces
                * (model.quantizer.codebook_size - 1).bit_length()
            ),
        },
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(model, train_loader, validation_loader, *, args, device, amp_enabled, metadata, stage1_path, stage1_step):
    checkpoint_dir = args.run_dir / "stage2" / "checkpoints"
    metrics_path = args.run_dir / "stage2" / "metrics.jsonl"
    parameters = list(model.encoder.parameters()) + list(model.decoder.parameters())
    optimizer = torch.optim.AdamW(
        parameters, lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2), weight_decay=args.weight_decay,
    )
    min_ratio = args.min_learning_rate / args.learning_rate
    def lr_scale(step):
        if args.warmup_steps and step < args.warmup_steps:
            return max(step, 1) / args.warmup_steps
        progress = min(1.0, max(0.0, (step - args.warmup_steps) / max(args.schedule_steps - args.warmup_steps, 1)))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    iterator = iter(train_loader)
    best_ce = math.inf
    model.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        totals, ces, commitments, gaussians = [], [], [], []
        ramp = min(1.0, step / args.gaussian_ramp_steps) if args.gaussian_ramp_steps else 1.0
        for _ in range(args.grad_accum_steps):
            try:
                input_ids = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                input_ids = next(iterator)
            input_ids = input_ids.to(device, non_blocking=True)
            attention = input_ids.ne(model.config.pad_token_id)
            with autocast_context(device, amp_enabled):
                output = model(input_ids, attention)
                ce = reconstruction_loss(output.logits, input_ids, model.config.pad_token_id)
                gaussian_loss, _ = gaussian_moment_regularizer(
                    output.z_hat, attention, preserve_scale=False
                )
                loss = (
                    ce + model.config.commitment_cost * output.commitment_loss
                    + ramp * args.gaussian_final_weight * gaussian_loss
                )
            (loss / args.grad_accum_steps).backward()
            totals.append(float(loss.detach().item()))
            ces.append(float(ce.detach().item()))
            commitments.append(float(output.commitment_loss.detach().item()))
            gaussians.append(float(gaussian_loss.detach().item()))
        torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        if step % args.log_steps == 0 or step == 1:
            write_jsonl(metrics_path, {
                "event": "train", "global_step": step,
                "loss": sum(totals) / len(totals),
                "reconstruction_ce": sum(ces) / len(ces),
                "commitment_loss": sum(commitments) / len(commitments),
                "gaussian_loss": sum(gaussians) / len(gaussians),
                "gaussian_ramp": ramp, "learning_rate": optimizer.param_groups[0]["lr"],
            })
        if step % args.eval_steps == 0 or step == args.steps:
            metrics = evaluate(
                model, validation_loader, device=device,
                pad_token_id=model.config.pad_token_id,
                amp_enabled=amp_enabled, max_batches=args.eval_batches,
            )
            write_jsonl(metrics_path, {"event": "validation", "global_step": step, **metrics})
            print(
                f"[Fourier/{model.mode}] step={step} CE={metrics['val_ce']:.6f} "
                f"token_acc={metrics['val_token_accuracy']:.3%} "
                f"sequence_acc={metrics['val_sequence_accuracy']:.3%}"
            )
            if metrics["val_ce"] < best_ce:
                best_ce = metrics["val_ce"]
                save_checkpoint(
                    checkpoint_dir / "best.pt", model, step=step, best_ce=best_ce,
                    args=args, data_metadata=metadata,
                    stage1_checkpoint=stage1_path, stage1_step=stage1_step,
                )
            save_checkpoint(
                checkpoint_dir / "latest.pt", model, step=step, best_ce=best_ce,
                args=args, data_metadata=metadata,
                stage1_checkpoint=stage1_path, stage1_step=stage1_step,
            )
            model.train()
    if not (checkpoint_dir / "best.pt").is_file():
        raise RuntimeError("training did not save a best checkpoint")


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    args.stage1_checkpoint = args.stage1_checkpoint.expanduser()
    if not args.stage1_checkpoint.is_file():
        raise SystemExit(f"Stage-1 checkpoint not found: {args.stage1_checkpoint}")
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise SystemExit(f"run directory is not empty: {args.run_dir}")
    metadata = json.loads((args.data_dir / "metadata.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(args.stage1_checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("stage") != "continuous":
        raise SystemExit("expected a continuous Stage-1 checkpoint")
    if checkpoint.get("data_metadata") not in (None, metadata):
        raise SystemExit("Stage-1 checkpoint dataset metadata differs")
    config = NCMTokenizerConfig.from_dict(checkpoint["config"])
    if int(metadata["sequence_length"]) != config.context_length:
        raise SystemExit("dataset sequence length differs from checkpoint")
    if int(metadata["vocab_size"]) != config.vocab_size:
        raise SystemExit("dataset vocabulary differs from checkpoint")
    if int(metadata["token_ids"]["[PAD]"]) != config.pad_token_id:
        raise SystemExit("dataset PAD token differs from checkpoint")
    if config.embed_dim % args.num_subspaces:
        raise SystemExit("embed_dim must be divisible by num_subspaces")
    if args.commitment_cost is not None:
        config = NCMTokenizerConfig.from_dict({**config.to_dict(), "commitment_cost": args.commitment_cost})
    model = FourierTokenizer(
        config, mode=args.mode, num_subspaces=args.num_subspaces,
        codebook_size=args.codebook_size, ema_decay=args.ema_decay,
        ema_epsilon=args.ema_epsilon, restart_threshold=args.restart_threshold,
    )
    model.encoder.load_state_dict(checkpoint["encoder"], strict=True)
    model.decoder.load_state_dict(checkpoint["decoder"], strict=True)
    stage1_step = int(checkpoint.get("global_step", -1))
    del checkpoint

    device = choose_device(args.device)
    amp_enabled = args.amp == "bf16" and device.type == "cuda"
    if amp_enabled and not torch.cuda.is_bf16_supported():
        raise SystemExit("BF16 was requested but this GPU does not support it")
    if args.amp == "bf16" and device.type != "cuda":
        print("BF16 autocast is CUDA-only; continuing in FP32")
    model.to(device)

    train_data = TokenChunkDataset(args.data_dir / "train.bin", config.context_length)
    val_data = TokenChunkDataset(args.data_dir / "validation.bin", config.context_length)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, generator=generator,
        drop_last=len(train_data) >= args.batch_size, num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False, drop_last=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    if not len(train_loader) or not len(val_loader):
        raise SystemExit("train/validation dataset must contain at least one batch")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "mode": args.mode, "model": config.to_dict(),
        "quantizer": {
            "num_subspaces": args.num_subspaces, "codebook_size": args.codebook_size,
            "ema_decay": config.ema_decay if args.ema_decay is None else args.ema_decay,
            "ema_epsilon": config.ema_epsilon if args.ema_epsilon is None else args.ema_epsilon,
            "restart_threshold": config.restart_threshold if args.restart_threshold is None else args.restart_threshold,
        },
        "training": safe_args(args), "stage1_global_step": stage1_step,
        "nominal_bits_per_sequence": (
            config.context_length * args.num_subspaces * (args.codebook_size - 1).bit_length()
        ),
    }
    (args.run_dir / "config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"mode={args.mode}; context={config.context_length}; embed={config.embed_dim}; "
        f"PQ={args.num_subspaces}x{args.codebook_size}; "
        f"nominal bitrate={run_config['nominal_bits_per_sequence']} bits/sequence"
    )
    calibration_counts = initialize_codebooks(
        model, train_loader, device=device, amp_enabled=amp_enabled,
        num_batches=args.kmeans_init_batches, max_vectors=args.kmeans_max_vectors,
        kmeans_iters=args.kmeans_iters,
    )
    print("k-means calibration vectors per subspace:", calibration_counts)
    train(
        model, train_loader, val_loader, args=args, device=device,
        amp_enabled=amp_enabled, metadata=metadata,
        stage1_path=args.stage1_checkpoint, stage1_step=stage1_step,
    )
    print(f"completed Fourier {args.mode}: {args.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
