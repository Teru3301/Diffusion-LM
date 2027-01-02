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
from torch.utils.data import DataLoader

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
from scripts.train_sem_teacher import sha256_file


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-checkpoint", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("data/ncm-wikipedia-ru-128"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/merge-sentences-128"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/sem-128-contextual-teacher"))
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
    parser.add_argument("--eval-batches", type=int, default=32)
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
    if not args.eval_only and args.checkpoint is not None:
        parser.error("--checkpoint is only used with --eval-only")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class TeacherNegativeQueue:
    """Detached teacher embeddings from previous microbatches."""

    def __init__(self, capacity: int, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.values = torch.empty((0, 0), device=device)

    def bank(self):
        return self.values if self.values.numel() else None

    @torch.no_grad()
    def enqueue(self, embeddings: torch.Tensor):
        if self.capacity == 0:
            return
        values = torch.nn.functional.normalize(
            embeddings.detach().to(self.device, dtype=torch.float32), dim=-1
        )
        if not self.values.numel():
            self.values = values[-self.capacity:].clone()
        else:
            self.values = torch.cat((self.values, values), dim=0)[-self.capacity:]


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
    contrastive_weight, coverage_weight, commitment_weight, negative_bank=None,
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
            teacher_tokens = teacher.encode(target_ids, target_mask)

    with autocast_context(device, amp_enabled):
        output = merger(
            left_latents.float(), right_latents.float(), left_mask, right_mask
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
            quantized_output, teacher_tokens, target_mask,
            temperature=temperature, negative_bank=negative_bank,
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

    return {
        "loss": loss,
        "semantic_cosine": components["semantic_cosine"],
        "coverage_similarity": components["coverage_similarity"],
        "student_pooled": components["student_pooled"].detach(),
        "teacher_pooled": components["teacher_pooled"],
        "input_mean_cosine": baseline_cosine.detach(),
        "commitment_loss": commitment.detach(),
    }


@torch.no_grad()
def evaluate(
    tokenizer, teacher, merger, loader, *,
    device, pad_token_id, amp_enabled, args,
):
    merger.eval()
    teacher.eval()
    totals = {
        "loss": 0.0,
        "semantic_cosine": 0.0,
        "coverage_similarity": 0.0,
        "input_mean_cosine": 0.0,
        "commitment_loss": 0.0,
    }
    student_vectors = []
    teacher_vectors = []
    count = 0
    for batch_index, (left_ids, right_ids, target_ids) in enumerate(loader):
        if args.eval_batches and batch_index >= args.eval_batches:
            break
        result = forward_batch(
            tokenizer, teacher, merger, left_ids, right_ids, target_ids,
            pad_token_id=pad_token_id, device=device, amp_enabled=amp_enabled,
            temperature=args.temperature,
            contrastive_weight=args.contrastive_weight,
            coverage_weight=args.coverage_weight,
            commitment_weight=args.commitment_weight,
            negative_bank=None,
        )
        batch_size = result["student_pooled"].shape[0]
        for key in totals:
            totals[key] += float(result[key].item()) * batch_size
        student_vectors.append(result["student_pooled"].float().cpu())
        teacher_vectors.append(result["teacher_pooled"].float().cpu())
        count += batch_size

    if count == 0:
        raise RuntimeError("validation split contains no eligible paired examples")

    student = torch.nn.functional.normalize(torch.cat(student_vectors), dim=-1)
    target = torch.nn.functional.normalize(torch.cat(teacher_vectors), dim=-1)
    similarities = student @ target.T
    max_k = min(10, count)
    top_indices = similarities.topk(max_k, dim=1).indices
    labels = torch.arange(count).unsqueeze(1)
    hits = top_indices.eq(labels)
    recalls = {
        f"val_retrieval_recall@{k}": float(
            hits[:, :min(k, max_k)].any(dim=1).float().mean()
        )
        for k in (1, 5, 10)
    }
    return {
        **{f"val_{key}": value / count for key, value in totals.items()},
        **recalls,
        "val_retrieval_accuracy": recalls["val_retrieval_recall@1"],
        "validation_pairs": count,
    }


def save_checkpoint(
    path, merger, *, step, best_loss, model_config,
    tokenizer_sha256, teacher_sha256, teacher_checkpoint,
    data_metadata, args,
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

    train_data = PackedSentenceChunkPairDataset(
        args.data_dir, "train", context_length=tokenizer_config.context_length
    )
    validation_data = PackedSentenceChunkPairDataset(
        args.data_dir, "validation", context_length=tokenizer_config.context_length
    )
    collate = lambda rows: collate_sentence_pairs(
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
    best_loss = float("inf")
    merger.train()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(args.grad_accum_steps):
            try:
                left_ids, right_ids, target_ids = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                left_ids, right_ids, target_ids = next(train_iter)
            result = forward_batch(
                tokenizer, teacher, merger, left_ids, right_ids, target_ids,
                pad_token_id=tokenizer_config.pad_token_id,
                device=device, amp_enabled=amp_enabled,
                temperature=args.temperature,
                contrastive_weight=args.contrastive_weight,
                coverage_weight=args.coverage_weight,
                commitment_weight=args.commitment_weight,
                negative_bank=queue.bank(),
            )
            (result["loss"] / args.grad_accum_steps).backward()
            queue.enqueue(result["teacher_pooled"])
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
            record = {"event": "validation", "global_step": step, "metrics": metrics}
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps(record, ensure_ascii=False))
            validation_loss = float(metrics["val_loss"])
            if validation_loss < best_loss:
                best_loss = validation_loss
                save_checkpoint(
                    args.run_dir / "checkpoints" / "best.pt", merger,
                    step=step, best_loss=best_loss, model_config=model_config,
                    tokenizer_sha256=tokenizer_sha256,
                    teacher_sha256=teacher_sha256,
                    teacher_checkpoint=args.teacher_checkpoint,
                    data_metadata=data_metadata, args=args,
                )
            save_checkpoint(
                args.run_dir / "checkpoints" / "latest.pt", merger,
                step=step, best_loss=best_loss, model_config=model_config,
                tokenizer_sha256=tokenizer_sha256,
                teacher_sha256=teacher_sha256,
                teacher_checkpoint=args.teacher_checkpoint,
                data_metadata=data_metadata, args=args,
            )
            merger.train()

    print(f"completed SEM v2 training: {args.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
