#!/usr/bin/env python3
"""Train the contextual denoising teacher used by SEM.

The teacher starts from the Fourier tokenizer's token embeddings and an
interpolated position table, then learns contextual layers with a BERT-style
80/10/10 masked-token objective on same-article 256-token pairs.
"""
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
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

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
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("data/ncm-wikipedia-ru-128"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/merge-sentences-128"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/sem-teacher-256-v2"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--mask-probability", type=float, default=0.15)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ffn-multiplier", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.eval_only and args.checkpoint is None:
        parser.error("--eval-only requires --checkpoint")
    if not args.eval_only and args.checkpoint is not None:
        parser.error("--checkpoint is only used with --eval-only")
    for name in (
        "batch_size", "grad_accum_steps", "steps", "eval_steps",
        "num_layers", "num_heads", "ffn_multiplier",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.num_workers < 0 or args.warmup_steps < 0 or args.eval_batches < 0:
        parser.error("workers, warmup and eval-batches must be non-negative")
    if args.learning_rate <= 0 or not 0 <= args.min_learning_rate < args.learning_rate:
        parser.error("invalid learning-rate settings")
    if args.weight_decay < 0 or args.max_grad_norm <= 0:
        parser.error("invalid weight decay or gradient norm")
    if not 0 < args.mask_probability < 1 or not 0 <= args.dropout < 1:
        parser.error("invalid mask probability or dropout")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def corrupt_tokens(
    input_ids, attention_mask, *,
    mask_probability, special_ids, vocab_size,
):
    valid = attention_mask.bool()
    eligible = valid.clone()
    for token_id in special_ids:
        eligible &= input_ids.ne(int(token_id))
    selected = (
        torch.rand(input_ids.shape, device=input_ids.device) < mask_probability
    ) & eligible

    # Guarantee at least one prediction target in every non-empty row.
    for row in range(input_ids.shape[0]):
        if eligible[row].any() and not selected[row].any():
            candidates = torch.nonzero(eligible[row], as_tuple=False).flatten()
            choice = torch.randint(candidates.numel(), (1,), device=input_ids.device)
            selected[row, candidates[choice]] = True

    corrupted = input_ids.clone()
    decisions = torch.rand(input_ids.shape, device=input_ids.device)
    mask_positions = selected & (decisions < 0.8)
    random_positions = selected & (decisions >= 0.8) & (decisions < 0.9)
    if random_positions.any():
        corrupted[random_positions] = torch.randint(
            4, vocab_size,
            (int(random_positions.sum().item()),),
            device=input_ids.device,
        )
    return corrupted, selected, mask_positions


def masked_loss(
    teacher, input_ids, attention_mask, *,
    mask_probability, special_ids,
):
    corrupted, selected, mask_positions = corrupt_tokens(
        input_ids,
        attention_mask,
        mask_probability=mask_probability,
        special_ids=special_ids,
        vocab_size=teacher.config.vocab_size,
    )
    hidden = teacher.encode(corrupted, attention_mask, mask_positions)
    logits = teacher.mlm_logits(hidden, selected)
    targets = input_ids[selected]
    loss = F.cross_entropy(logits.float(), targets)
    correct = int((logits.argmax(dim=-1) == targets).sum().item())
    return loss, correct, int(selected.sum().item())


@torch.no_grad()
def evaluate(
    teacher, loader, *, device, pad_id, bos_id, eos_id,
    amp_enabled, args,
):
    teacher.eval()
    loss_sum = 0.0
    correct = count = batches = 0
    cpu_rng = torch.random.get_rng_state()
    torch.manual_seed(args.seed + 900_001)
    cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed + 900_001)
    try:
        for batch_index, (_, _, target_ids) in enumerate(loader):
            if args.eval_batches and batch_index >= args.eval_batches:
                break
            target_ids = target_ids.to(device, non_blocking=True)
            attention_mask = target_ids.ne(pad_id)
            with autocast_context(device, amp_enabled):
                loss, batch_correct, batch_count = masked_loss(
                    teacher, target_ids, attention_mask,
                    mask_probability=args.mask_probability,
                    special_ids=(pad_id, bos_id, eos_id),
                )
            loss_sum += float(loss.item()) * batch_count
            correct += batch_correct
            count += batch_count
            batches += 1
    finally:
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    if count == 0:
        raise RuntimeError("teacher validation has no masked tokens")
    return {
        "val_mlm_loss": loss_sum / count,
        "val_mlm_accuracy": correct / count,
        "masked_tokens": count,
        "validation_batches": batches,
    }


def save_checkpoint(
    path, teacher, *, step, best_loss, tokenizer_sha256, args, data_metadata,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "sem_contextual_teacher_v1",
        "model": {
            key: value.detach().cpu() for key, value in teacher.state_dict().items()
        },
        "model_config": teacher.config.to_dict(),
        "global_step": int(step),
        "best_validation_mlm_loss": float(best_loss),
        "tokenizer_checkpoint_sha256": tokenizer_sha256,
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

    tokenizer, tokenizer_config = load_frozen_tokenizer(args, data_metadata, device)
    tokenizer_sha256 = sha256_file(args.tokenizer_checkpoint)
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
    teacher = ContextualTeacher.from_tokenizer(
        tokenizer, num_layers=args.num_layers, num_heads=args.num_heads,
        ffn_multiplier=args.ffn_multiplier, dropout=args.dropout,
        target_length=2 * tokenizer_config.context_length,
    ).to(device)
    print(
        f"[SEM Teacher] train_pairs={len(train_data):,} "
        f"validation_pairs={len(validation_data):,} "
        f"context={teacher.config.context_length} "
        f"dim={teacher.config.embed_dim} layers={teacher.config.num_layers}"
    )

    special_ids = (
        tokenizer_config.pad_token_id,
        int(data_metadata["token_ids"]["[BOS]"]),
        int(data_metadata["token_ids"]["[EOS]"]),
    )
    if args.eval_only:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint.get("stage") != "sem_contextual_teacher_v1":
            raise RuntimeError("checkpoint is not a SEM contextual teacher")
        if checkpoint.get("tokenizer_checkpoint_sha256") != tokenizer_sha256:
            raise RuntimeError("teacher checkpoint uses a different tokenizer checkpoint")
        teacher = ContextualTeacher.from_checkpoint(checkpoint).to(device).eval()
        metrics = evaluate(
            teacher, validation_loader, device=device,
            pad_id=special_ids[0], bos_id=special_ids[1], eos_id=special_ids[2],
            amp_enabled=amp_enabled, args=args,
        )
        print(json.dumps({
            "event": "sem_teacher_evaluation",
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
        "stage": "sem_contextual_teacher_v1",
        "model": teacher.config.to_dict(),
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
        teacher.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    def lr_lambda(step):
        if args.warmup_steps and step < args.warmup_steps:
            return float(step + 1) / float(args.warmup_steps)
        progress = (step - args.warmup_steps) / max(args.steps - args.warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        ratio = args.min_learning_rate / args.learning_rate
        return ratio + (1.0 - ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    train_iter = iter(train_loader)
    metrics_path = args.run_dir / "metrics.jsonl"
    best_loss = float("inf")
    teacher.train()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        correct_sum = token_sum = 0
        for _ in range(args.grad_accum_steps):
            try:
                _, _, target_ids = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                _, _, target_ids = next(train_iter)
            target_ids = target_ids.to(device, non_blocking=True)
            attention_mask = target_ids.ne(tokenizer_config.pad_token_id)
            with autocast_context(device, amp_enabled):
                loss, correct, count = masked_loss(
                    teacher, target_ids, attention_mask,
                    mask_probability=args.mask_probability,
                    special_ids=special_ids,
                )
            (loss / args.grad_accum_steps).backward()
            loss_sum += float(loss.detach().item())
            correct_sum += correct
            token_sum += count

        grad_norm = torch.nn.utils.clip_grad_norm_(
            teacher.parameters(), args.max_grad_norm
        )
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 25 == 0:
            print(
                f"[SEM Teacher] step={step} "
                f"mlm_loss={loss_sum / args.grad_accum_steps:.5f} "
                f"masked_acc={correct_sum / max(token_sum, 1):.4f} "
                f"grad_norm={float(grad_norm):.3f} "
                f"lr={scheduler.get_last_lr()[0]:.3e}"
            )

        if step % args.eval_steps == 0 or step == args.steps:
            metrics = evaluate(
                teacher, validation_loader, device=device,
                pad_id=tokenizer_config.pad_token_id,
                bos_id=special_ids[1], eos_id=special_ids[2],
                amp_enabled=amp_enabled, args=args,
            )
            record = {"event": "validation", "global_step": step, "metrics": metrics}
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps(record, ensure_ascii=False))
            validation_loss = float(metrics["val_mlm_loss"])
            if validation_loss < best_loss:
                best_loss = validation_loss
                save_checkpoint(
                    args.run_dir / "checkpoints" / "best.pt", teacher,
                    step=step, best_loss=best_loss,
                    tokenizer_sha256=tokenizer_sha256,
                    args=args, data_metadata=data_metadata,
                )
            save_checkpoint(
                args.run_dir / "checkpoints" / "latest.pt", teacher,
                step=step, best_loss=best_loss,
                tokenizer_sha256=tokenizer_sha256,
                args=args, data_metadata=data_metadata,
            )
            teacher.train()

    print(f"completed contextual SEM teacher training: {args.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
