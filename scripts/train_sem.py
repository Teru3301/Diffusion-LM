#!/usr/bin/env python3
"""Train Semantic Embedding Merger (SEM) for 2x-context semantic compression.

The frozen Fourier tokenizer encodes each 128-token side independently.
A frozen copy of its encoder, with interpolated positional embeddings, reads
the concatenated 256-token text and acts as the semantic distillation teacher.
SEM outputs 128 latent vectors, which are re-quantized through the frozen
Fourier PQ codebooks to preserve the project's S interface.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cdlm.merge.sem import (
    SEMOutput,
    SemanticEmbeddingMerger,
    build_long_context_teacher,
    masked_mean_pool,
    semantic_distillation_loss,
)
from scripts.train_merge_perceiver import (
    PackedSentenceChunkPairDataset,
    autocast_context,
    choose_device,
    collate_sentence_pairs,
    load_frozen_tokenizer,
)
from cdlm.ncm_tokenizer.config import NCMTokenizerConfig


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("data/ncm-wikipedia-ru-128"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/merge-sentences-128"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/sem-128"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--contrastive-weight", type=float, default=0.5)
    parser.add_argument("--coverage-weight", type=float, default=0.25)
    parser.add_argument("--commitment-weight", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--input-layers", type=int, default=1)
    parser.add_argument("--perceiver-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ffn-multiplier", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    positive = {
        "batch-size": args.batch_size,
        "grad-accum-steps": args.grad_accum_steps,
        "steps": args.steps,
        "eval-steps": args.eval_steps,
        "input-layers": args.input_layers,
        "perceiver-layers": args.perceiver_layers,
        "num-heads": args.num_heads,
        "ffn-multiplier": args.ffn_multiplier,
    }
    for name, value in positive.items():
        if value <= 0:
            parser.error(f"--{name} must be positive")
    if min(args.num_workers, args.warmup_steps, args.eval_batches) < 0:
        parser.error("workers, warmup and eval-batches must be non-negative")
    if args.learning_rate <= 0 or args.min_learning_rate < 0 or args.min_learning_rate >= args.learning_rate:
        parser.error("invalid learning-rate settings")
    if args.weight_decay < 0 or args.max_grad_norm <= 0:
        parser.error("invalid weight decay or gradient norm")
    if min(args.contrastive_weight, args.coverage_weight, args.commitment_weight) < 0:
        parser.error("loss weights must be non-negative")
    if args.temperature <= 0 or not 0 <= args.dropout < 1:
        parser.error("invalid temperature or dropout")
    if args.eval_only and args.checkpoint is None:
        parser.error("--eval-only requires --checkpoint")
    if not args.eval_only and args.checkpoint is not None:
        parser.error("--checkpoint is only used with --eval-only")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def forward_batch(
    tokenizer,
    teacher,
    merger,
    left_ids,
    right_ids,
    target_ids,
    *,
    pad_token_id,
    device,
    amp_enabled,
    temperature,
    contrastive_weight,
    coverage_weight,
    commitment_weight,
):
    left_ids = left_ids.to(device, non_blocking=True)
    right_ids = right_ids.to(device, non_blocking=True)
    target_ids = target_ids.to(device, non_blocking=True)
    left_mask = left_ids.ne(pad_token_id)
    right_mask = right_ids.ne(pad_token_id)
    target_mask = target_ids.ne(pad_token_id)

    with torch.no_grad():
        _, left_latents = tokenizer.encode_latents(left_ids, left_mask)
        _, right_latents = tokenizer.encode_latents(right_ids, right_mask)
        with autocast_context(device, amp_enabled):
            teacher_tokens = teacher(target_ids, ~target_mask)

    with autocast_context(device, amp_enabled):
        output = merger(
            left_latents.float(),
            right_latents.float(),
            left_mask,
            right_mask,
        )
        quantized, _, commitment = tokenizer.quantize_latents(
            output.memory, output.valid_mask
        )
        quantized_output = SEMOutput(
            memory=quantized,
            valid_mask=output.valid_mask,
            pooled=merger.pool_memory(quantized, output.valid_mask),
        )
        components = semantic_distillation_loss(
            quantized_output,
            teacher_tokens,
            target_mask,
            temperature=temperature,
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
        input_pooled = F.normalize(
            masked_mean_pool(combined_inputs, combined_mask).float(), dim=-1
        )
        teacher_pooled = components["teacher_pooled"]
        baseline_cosine = (
            input_pooled * teacher_pooled
        ).sum(dim=-1).mean()

    return {
        "loss": loss,
        "cosine_loss": components["cosine_loss"].detach(),
        "contrastive_loss": components["contrastive_loss"].detach(),
        "coverage_loss": components["coverage_loss"].detach(),
        "semantic_cosine": components["semantic_cosine"],
        "coverage_similarity": components["coverage_similarity"],
        "retrieval_accuracy": components["retrieval_accuracy"],
        "input_mean_cosine": baseline_cosine.detach(),
        "commitment_loss": commitment.detach(),
    }


@torch.no_grad()
def evaluate(
    tokenizer,
    teacher,
    merger,
    loader,
    *,
    device,
    pad_token_id,
    amp_enabled,
    args,
):
    merger.eval()
    teacher.eval()
    totals = {
        "loss": 0.0,
        "semantic_cosine": 0.0,
        "coverage_similarity": 0.0,
        "retrieval_accuracy": 0.0,
        "input_mean_cosine": 0.0,
        "commitment_loss": 0.0,
    }
    count = 0
    for batch_index, (left_ids, right_ids, target_ids) in enumerate(loader):
        if args.eval_batches and batch_index >= args.eval_batches:
            break
        result = forward_batch(
            tokenizer,
            teacher,
            merger,
            left_ids,
            right_ids,
            target_ids,
            pad_token_id=pad_token_id,
            device=device,
            amp_enabled=amp_enabled,
            temperature=args.temperature,
            contrastive_weight=args.contrastive_weight,
            coverage_weight=args.coverage_weight,
            commitment_weight=args.commitment_weight,
        )
        for key in totals:
            totals[key] += float(result[key].item())
        count += 1
    if count == 0:
        raise RuntimeError("validation split contains no eligible paired examples")
    return {f"val_{key}": value / count for key, value in totals.items()} | {
        "validation_batches": count
    }


def save_checkpoint(
    path,
    merger,
    *,
    step,
    best_loss,
    model_config,
    tokenizer_checkpoint,
    tokenizer_sha256,
    data_metadata,
    args,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "semantic_embedding_merger_v1",
        "architecture_version": 1,
        "model": {
            key: value.detach().cpu()
            for key, value in merger.state_dict().items()
        },
        "model_config": model_config,
        "global_step": int(step),
        "best_validation_loss": float(best_loss),
        "tokenizer_checkpoint": str(tokenizer_checkpoint),
        "tokenizer_checkpoint_sha256": tokenizer_sha256,
        "teacher": {
            "type": "frozen_cdml_encoder_extended_context",
            "context_length": 2 * int(model_config["slots"]),
            "position_interpolation": "linear",
        },
        "data_metadata": data_metadata,
        "training_args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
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
    tokenizer_checkpoint = torch.load(
        args.tokenizer_checkpoint, map_location="cpu", weights_only=True
    )
    teacher = build_long_context_teacher(
        tokenizer_config,
        tokenizer_checkpoint["model"],
        target_length=2 * tokenizer_config.context_length,
    ).to(device).eval()
    if tokenizer_config.encoder_layers == 0:
        print(
            "[SEM] WARNING: tokenizer encoder has zero Transformer layers; "
            "the extended-context teacher is non-contextual. Treat this run "
            "as a weak teacher baseline, not a semantic-quality result."
        )

    tokenizer_sha256 = sha256_file(args.tokenizer_checkpoint)
    context_length = tokenizer_config.context_length
    pad_id = tokenizer_config.pad_token_id
    collate = lambda rows: collate_sentence_pairs(
        rows, pad_token_id=pad_id, context_length=context_length
    )
    train_data = PackedSentenceChunkPairDataset(
        args.data_dir, "train", context_length=context_length
    )
    validation_data = PackedSentenceChunkPairDataset(
        args.data_dir, "validation", context_length=context_length
    )
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate,
    )
    print(
        f"[SEM] train_pairs={len(train_data):,} "
        f"validation_pairs={len(validation_data):,} "
        f"input={context_length}+{context_length} "
        f"output={context_length} dim={tokenizer_config.embed_dim}"
    )

    model_config = {
        "embed_dim": tokenizer_config.embed_dim,
        "slots": context_length,
        "input_layers": args.input_layers,
        "perceiver_layers": args.perceiver_layers,
        "num_heads": args.num_heads,
        "ffn_multiplier": args.ffn_multiplier,
        "dropout": args.dropout,
    }
    merger = build_model(tokenizer_config, args).to(device)

    if args.eval_only:
        checkpoint = torch.load(
            args.checkpoint, map_location="cpu", weights_only=True
        )
        if checkpoint.get("stage") != "semantic_embedding_merger_v1":
            raise RuntimeError("checkpoint is not a SEM checkpoint")
        if checkpoint.get("tokenizer_checkpoint_sha256") != tokenizer_sha256:
            raise RuntimeError("checkpoint uses a different tokenizer checkpoint")
        merger = SemanticEmbeddingMerger(**checkpoint["model_config"]).to(device)
        merger.load_state_dict(checkpoint["model"], strict=True)
        metrics = evaluate(
            tokenizer, teacher, merger, validation_loader,
            device=device, pad_token_id=pad_id,
            amp_enabled=amp_enabled, args=args,
        )
        print(json.dumps({
            "event": "sem_evaluation",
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
        "stage": "semantic_embedding_merger_v1",
        "model": model_config,
        "teacher": {
            "type": "frozen_cdml_encoder_extended_context",
            "context_length": 2 * context_length,
            "position_interpolation": "linear",
            "encoder_layers": tokenizer_config.encoder_layers,
        },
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
        merger.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    def lr_lambda(step: int) -> float:
        if args.warmup_steps and step < args.warmup_steps:
            return float(step + 1) / float(args.warmup_steps)
        progress = (step - args.warmup_steps) / max(
            args.steps - args.warmup_steps, 1
        )
        progress = min(max(progress, 0.0), 1.0)
        min_ratio = args.min_learning_rate / args.learning_rate
        return min_ratio + (1.0 - min_ratio) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    metrics_path = args.run_dir / "metrics.jsonl"
    train_iter = iter(train_loader)
    best_loss = float("inf")
    merger.train()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        for _ in range(args.grad_accum_steps):
            try:
                left_ids, right_ids, target_ids = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                left_ids, right_ids, target_ids = next(train_iter)
            result = forward_batch(
                tokenizer,
                teacher,
                merger,
                left_ids,
                right_ids,
                target_ids,
                pad_token_id=pad_id,
                device=device,
                amp_enabled=amp_enabled,
                temperature=args.temperature,
                contrastive_weight=args.contrastive_weight,
                coverage_weight=args.coverage_weight,
                commitment_weight=args.commitment_weight,
            )
            (result["loss"] / args.grad_accum_steps).backward()
            accumulated_loss += float(result["loss"].detach().item())

        grad_norm = nn.utils.clip_grad_norm_(
            merger.parameters(), args.max_grad_norm
        )
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 25 == 0:
            print(
                f"[SEM] step={step} "
                f"loss={accumulated_loss / args.grad_accum_steps:.6f} "
                f"grad_norm={float(grad_norm):.4f} "
                f"lr={scheduler.get_last_lr()[0]:.3e}"
            )

        if step % args.eval_steps == 0 or step == args.steps:
            metrics = evaluate(
                tokenizer, teacher, merger, validation_loader,
                device=device, pad_token_id=pad_id,
                amp_enabled=amp_enabled, args=args,
            )
            record = {
                "event": "validation",
                "global_step": step,
                "metrics": metrics,
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps(record, ensure_ascii=False))
            validation_loss = float(metrics["val_loss"])
            if validation_loss < best_loss:
                best_loss = validation_loss
                save_checkpoint(
                    args.run_dir / "checkpoints" / "best.pt",
                    merger,
                    step=step,
                    best_loss=best_loss,
                    model_config=model_config,
                    tokenizer_checkpoint=args.tokenizer_checkpoint,
                    tokenizer_sha256=tokenizer_sha256,
                    data_metadata=data_metadata,
                    args=args,
                )
            save_checkpoint(
                args.run_dir / "checkpoints" / "latest.pt",
                merger,
                step=step,
                best_loss=best_loss,
                model_config=model_config,
                tokenizer_checkpoint=args.tokenizer_checkpoint,
                tokenizer_sha256=tokenizer_sha256,
                data_metadata=data_metadata,
                args=args,
            )
            merger.train()

    print(f"completed SEM training: {args.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
