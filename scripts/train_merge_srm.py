#!/usr/bin/env python3
"""Train or evaluate the SRM-inspired Merge block on Stage-A sentence reconstruction."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cdlm.merge.data import SentenceSequenceDataset, collate_sentence_batch
from cdlm.merge.srm import StreamingRecurrentMemoryMerge
from cdlm.ncm_tokenizer.config import NCMTokenizerConfig
from cdlm.ncm_tokenizer.fourier import FourierTokenizer


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("data/ncm-wikipedia-ru-128"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/merge-sentences-128"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/merge-srm-stage-a-v2"))
    parser.add_argument("--checkpoint", type=Path, default=None, help="Merge checkpoint to load for evaluation")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--schedule-steps", type=int, default=2000)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--latent-weight", type=float, default=0.1)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=32, help="0 evaluates the full validation split")
    parser.add_argument("--num-examples", type=int, default=0, help="Decode this many validation examples in eval-only mode")
    parser.add_argument("--log-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--key-dim", type=int, default=64)
    parser.add_argument("--value-dim", type=int, default=256)
    parser.add_argument("--tracking-dim", type=int, default=32)
    parser.add_argument("--clock-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ffn-multiplier", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    args = parser.parse_args(argv)

    positive = {
        "batch-size": args.batch_size, "grad-accum-steps": args.grad_accum_steps,
        "steps": args.steps, "schedule-steps": args.schedule_steps,
        "eval-steps": args.eval_steps, "log-steps": args.log_steps,
        "key-dim": args.key_dim, "value-dim": args.value_dim,
        "tracking-dim": args.tracking_dim, "clock-dim": args.clock_dim,
        "num-heads": args.num_heads, "ffn-multiplier": args.ffn_multiplier,
    }
    for name, value in positive.items():
        if value <= 0:
            parser.error(f"--{name} must be positive")
    if min(args.num_workers, args.warmup_steps, args.eval_batches, args.num_examples) < 0:
        parser.error("worker, warmup, evaluation, and example limits must be non-negative")
    if args.learning_rate <= 0 or args.min_learning_rate < 0 or args.min_learning_rate >= args.learning_rate:
        parser.error("invalid learning-rate settings")
    if args.weight_decay < 0 or args.max_grad_norm <= 0 or args.latent_weight < 0:
        parser.error("invalid weight decay, gradient norm, or latent weight")
    if not 0 <= args.dropout < 1:
        parser.error("--dropout must be in [0, 1)")
    if args.eval_only and args.checkpoint is None:
        parser.error("--eval-only requires --checkpoint")
    if args.num_examples and not args.eval_only:
        parser.error("--num-examples is only available with --eval-only")
    if not args.eval_only and args.checkpoint is not None:
        parser.error("--checkpoint is only used with --eval-only")
    return args


def choose_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA was requested but is unavailable")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_frozen_tokenizer(args, sentence_metadata: dict[str, Any], device: torch.device):
    source_dir = args.tokenizer_dir
    source_meta_path = source_dir / "metadata.json"
    source_tokenizer_path = source_dir / "tokenizer.json"
    if not source_meta_path.is_file() or not source_tokenizer_path.is_file():
        raise FileNotFoundError("tokenizer-dir must contain metadata.json and tokenizer.json")
    source_metadata = json.loads(source_meta_path.read_text(encoding="utf-8"))
    if sha256_file(source_tokenizer_path) != sentence_metadata["source_tokenizer_sha256"]:
        raise RuntimeError("sentence dataset was built with a different BPE tokenizer file")

    checkpoint = torch.load(args.tokenizer_checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("stage") != "fourier_quantized" or checkpoint.get("mode") != "channels":
        raise RuntimeError("tokenizer checkpoint must be a Fourier Channels quantized checkpoint")
    checkpoint_metadata = checkpoint.get("data_metadata") or {}
    for key in ("dataset_name", "dataset_config", "dataset_revision", "vocab_size", "token_ids"):
        if checkpoint_metadata.get(key) != source_metadata.get(key):
            raise RuntimeError(f"Fourier checkpoint and tokenizer metadata differ at {key}")
    config = NCMTokenizerConfig.from_dict(checkpoint["config"])
    if config.context_length != int(sentence_metadata["context_length"]):
        raise RuntimeError("sentence dataset context length differs from Fourier checkpoint")
    if config.vocab_size != int(sentence_metadata["vocab_size"]):
        raise RuntimeError("sentence dataset vocabulary differs from Fourier checkpoint")
    if config.pad_token_id != int(sentence_metadata["token_ids"]["[PAD]"]):
        raise RuntimeError("sentence dataset PAD ID differs from Fourier checkpoint")

    quantizer = checkpoint["quantizer"]
    model = FourierTokenizer(
        config,
        mode="channels",
        num_subspaces=int(quantizer["num_subspaces"]),
        codebook_size=int(quantizer["codebook_size"]),
        ema_decay=float(quantizer["ema_decay"]),
        ema_epsilon=float(quantizer["ema_epsilon"]),
        restart_threshold=float(quantizer["restart_threshold"]),
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.to(device).eval()
    return model, config, checkpoint


def make_contiguous_pairs(
    targets: torch.Tensor,
    pad_token_id: int,
    *,
    deterministic: bool,
    generator: torch.Generator | None = None,
):
    """Split each BOS...EOS sentence into adjacent non-empty prefix/suffix parts."""
    if targets.ndim != 2:
        raise ValueError("targets must have shape [B, context_length]")
    batch, length = targets.shape
    left = torch.full_like(targets, pad_token_id)
    right = torch.full_like(targets, pad_token_id)
    target_mask = targets.ne(pad_token_id)
    for row in range(batch):
        tokens = targets[row][target_mask[row]]
        count = int(tokens.numel())
        if count < 4:
            raise ValueError("Stage A sentences require BOS, at least two content tokens, and EOS")
        if deterministic:
            cut = min(count - 2, max(2, count // 2))
        else:
            cut = int(torch.randint(2, count - 1, (1,), generator=generator).item())
        left[row, :cut] = tokens[:cut]
        right_count = count - cut
        right[row, :right_count] = tokens[cut:]
    return left, right, left.ne(pad_token_id), right.ne(pad_token_id), target_mask


def latent_alignment_loss(predicted: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    cosine = F.cosine_similarity(predicted.float(), target.float(), dim=-1, eps=1e-6)
    weights = mask.to(cosine.dtype)
    return ((1.0 - cosine) * weights).sum() / weights.sum().clamp_min(1.0)


def forward_batch(
    tokenizer: FourierTokenizer,
    merge: StreamingRecurrentMemoryMerge,
    targets: torch.Tensor,
    *,
    pad_token_id: int,
    latent_weight: float,
    amp_enabled: bool,
    device: torch.device,
    pair_generator: torch.Generator | None,
    deterministic_split: bool,
    include_concat_baseline: bool = False,
):
    left, right, left_mask, right_mask, target_mask = make_contiguous_pairs(
        targets, pad_token_id, deterministic=deterministic_split, generator=pair_generator
    )
    with torch.no_grad(), autocast_context(device, amp_enabled):
        _, left_latents = tokenizer.encode_latents(left, left_mask)
        _, right_latents = tokenizer.encode_latents(right, right_mask)
        _, target_latents = tokenizer.encode_latents(targets, target_mask)

    concat_logits = None
    if include_concat_baseline:
        concatenated = torch.zeros_like(target_latents)
        for row in range(targets.shape[0]):
            left_length = int(left_mask[row].sum().item())
            right_length = int(right_mask[row].sum().item())
            concatenated[row, :left_length] = left_latents[row, :left_length]
            concatenated[row, left_length:left_length + right_length] = right_latents[row, :right_length]
        concat_quantized, _, _ = tokenizer.quantize_latents(concatenated, target_mask)
        with autocast_context(device, amp_enabled):
            concat_logits = tokenizer.decoder(concat_quantized, ~target_mask)

    merged = merge(
        left_latents.float(), right_latents.float(),
        left_mask, right_mask,
    )
    if not torch.equal(merged.valid_mask, target_mask):
        raise RuntimeError("Stage-A contiguous merge mask does not match the source sentence mask")
    quantized_latents, output_indices, commitment = tokenizer.quantize_latents(
        merged.memory, merged.valid_mask
    )
    with autocast_context(device, amp_enabled):
        logits = tokenizer.decoder(quantized_latents, ~merged.valid_mask)
    text_loss = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=pad_token_id,
    )
    latent_loss = latent_alignment_loss(quantized_latents, target_latents, target_mask)
    total_loss = text_loss + latent_weight * latent_loss
    return {
        "loss": total_loss,
        "text_loss": text_loss.detach(),
        "latent_loss": latent_loss.detach(),
        "commitment_loss": commitment.detach(),
        "logits": logits,
        "indices": output_indices,
        "target_mask": target_mask,
        "tracking": merged.tracking,
        "concat_logits": concat_logits,
    }


@torch.no_grad()
def evaluate(
    tokenizer: FourierTokenizer,
    merge: StreamingRecurrentMemoryMerge,
    loader: DataLoader,
    *,
    device: torch.device,
    pad_token_id: int,
    amp_enabled: bool,
    latent_weight: float,
    max_batches: int,
    text_tokenizer=None,
    num_examples: int = 0,
):
    merge.eval()
    tokenizer.eval()
    loss_sum = text_loss_sum = latent_loss_sum = 0.0
    correct = valid_tokens = exact = valid_sequences = 0
    baseline_loss_sum = baseline_correct = baseline_exact = 0
    concat_loss_sum = concat_correct = concat_exact = 0
    examples = []
    batches = 0
    pair_generator = torch.Generator().manual_seed(20270102)
    for batch_index, targets in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        targets = targets.to(device, non_blocking=True)
        outputs = forward_batch(
            tokenizer, merge, targets,
            pad_token_id=pad_token_id,
            latent_weight=latent_weight,
            amp_enabled=amp_enabled,
            device=device,
            pair_generator=pair_generator,
            deterministic_split=True,
            include_concat_baseline=True,
        )
        mask = outputs["target_mask"]
        count = int(mask.sum().item())
        predictions = outputs["logits"].argmax(dim=-1)
        correct += int((predictions.eq(targets) & mask).sum().item())
        nonempty = mask.any(dim=1)
        exact += int(((predictions.eq(targets) | ~mask).all(dim=1) & nonempty).sum().item())
        valid_sequences += int(nonempty.sum().item())
        valid_tokens += count

        # Full-sentence frozen-tokenizer reconstruction is the reference ceiling
        # for the same encoder, PQ codebooks, and diagnostic decoder.
        with autocast_context(device, amp_enabled):
            full_output = tokenizer(targets, mask)
        full_predictions = full_output.logits.argmax(dim=-1)
        full_ce = F.cross_entropy(
            full_output.logits.float().reshape(-1, full_output.logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=pad_token_id,
        )
        baseline_loss_sum += float(full_ce.item()) * count
        baseline_correct += int((full_predictions.eq(targets) & mask).sum().item())
        baseline_exact += int(
            ((full_predictions.eq(targets) | ~mask).all(dim=1) & nonempty).sum().item()
        )

        concat_predictions = outputs["concat_logits"].argmax(dim=-1)
        concat_ce = F.cross_entropy(
            outputs["concat_logits"].float().reshape(-1, outputs["concat_logits"].shape[-1]),
            targets.reshape(-1),
            ignore_index=pad_token_id,
        )
        concat_loss_sum += float(concat_ce.item()) * count
        concat_correct += int((concat_predictions.eq(targets) & mask).sum().item())
        concat_exact += int(
            ((concat_predictions.eq(targets) | ~mask).all(dim=1) & nonempty).sum().item()
        )

        if text_tokenizer is not None and len(examples) < num_examples:
            for row in range(targets.shape[0]):
                if len(examples) >= num_examples:
                    break
                valid = mask[row]
                examples.append({
                    "reference": text_tokenizer.decode(targets[row][valid].tolist()),
                    "concat_prediction": text_tokenizer.decode(concat_predictions[row][valid].tolist()),
                    "merge_prediction": text_tokenizer.decode(predictions[row][valid].tolist()),
                })

        text_value = float(outputs["text_loss"].item())
        latent_value = float(outputs["latent_loss"].item())
        text_loss_sum += text_value * count
        latent_loss_sum += latent_value * count
        loss_sum += float(outputs["loss"].item()) * count
        batches += 1
    if valid_tokens == 0:
        raise RuntimeError("validation split contains no eligible sentence tokens")
    return {
        "val_loss": loss_sum / valid_tokens,
        "val_ce": text_loss_sum / valid_tokens,
        "val_latent_loss": latent_loss_sum / valid_tokens,
        "val_token_accuracy": correct / valid_tokens,
        "val_exact_sequence_accuracy": exact / max(valid_sequences, 1),
        "full_context_baseline_ce": baseline_loss_sum / valid_tokens,
        "full_context_baseline_token_accuracy": baseline_correct / valid_tokens,
        "full_context_baseline_exact_sequence_accuracy": baseline_exact / max(valid_sequences, 1),
        "concat_baseline_ce": concat_loss_sum / valid_tokens,
        "concat_baseline_token_accuracy": concat_correct / valid_tokens,
        "concat_baseline_exact_sequence_accuracy": concat_exact / max(valid_sequences, 1),
        "valid_tokens": valid_tokens,
        "valid_sequences": valid_sequences,
        "batches_evaluated": batches,
        **({"examples": examples} if num_examples else {}),
    }


def save_checkpoint(
    path: Path,
    merge: StreamingRecurrentMemoryMerge,
    *,
    step: int,
    best_ce: float,
    args,
    tokenizer_checkpoint_sha256: str,
    model_config: dict[str, Any],
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "srm_merge_stage_a_v2",
        "architecture_version": 2,
        "model": {key: value.detach().cpu() for key, value in merge.state_dict().items()},
        "model_config": model_config,
        "global_step": int(step),
        "best_validation_ce": float(best_ce),
        "tokenizer_checkpoint": str(args.tokenizer_checkpoint),
        "tokenizer_checkpoint_sha256": tokenizer_checkpoint_sha256,
        "training_args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "training_regime": "A_contiguous_sentence_reconstruction",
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

    if not args.tokenizer_checkpoint.is_file():
        raise FileNotFoundError(f"Fourier checkpoint not found: {args.tokenizer_checkpoint}")
    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"sentence metadata not found: {metadata_path}")
    sentence_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if sentence_metadata.get("stage") != "merge_sentence_data":
        raise RuntimeError("data-dir is not a prepared Merge sentence dataset")

    device = choose_device(args.device)
    amp_enabled = args.amp == "bf16" and device.type == "cuda"
    if amp_enabled and not torch.cuda.is_bf16_supported():
        raise SystemExit("BF16 was requested but this GPU does not support it")
    tokenizer, tokenizer_config, tokenizer_checkpoint = load_frozen_tokenizer(
        args, sentence_metadata, device
    )
    tokenizer_checkpoint_sha256 = sha256_file(args.tokenizer_checkpoint)
    pad_id = tokenizer_config.pad_token_id
    context_length = tokenizer_config.context_length

    collate = lambda rows: collate_sentence_batch(
        rows, pad_token_id=pad_id, context_length=context_length
    )
    train_data = SentenceSequenceDataset(args.data_dir, "train")
    validation_data = SentenceSequenceDataset(args.data_dir, "validation")
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        drop_last=len(train_data) >= args.batch_size,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        collate_fn=collate,
    )
    validation_loader = DataLoader(
        validation_data, batch_size=args.batch_size, shuffle=False, drop_last=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        collate_fn=collate,
    )
    if len(train_loader) == 0 or len(validation_loader) == 0:
        raise RuntimeError("train/validation sentence data must both contain at least one batch")

    model_config = {
        "embed_dim": tokenizer_config.embed_dim,
        "slots": context_length,
        "key_dim": args.key_dim,
        "value_dim": args.value_dim,
        "tracking_dim": args.tracking_dim,
        "clock_dim": args.clock_dim,
        "num_heads": args.num_heads,
        "ffn_multiplier": args.ffn_multiplier,
        "dropout": args.dropout,
    }
    merge = StreamingRecurrentMemoryMerge(**model_config).to(device)
    if args.eval_only:
        if not args.checkpoint.is_file():
            raise FileNotFoundError(f"Merge checkpoint not found: {args.checkpoint}")
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if saved.get("stage") != "srm_merge_stage_a_v2":
            raise RuntimeError(
                "checkpoint is not a copy-preserving Stage-A v2 checkpoint; "
                "the previous SRM checkpoint is architecturally incompatible"
            )
        if saved.get("tokenizer_checkpoint_sha256") != tokenizer_checkpoint_sha256:
            raise RuntimeError("Merge checkpoint was trained with a different Fourier tokenizer checkpoint")
        model_config = saved["model_config"]
        merge = StreamingRecurrentMemoryMerge(**model_config).to(device)
        merge.load_state_dict(saved["model"], strict=True)
        text_tokenizer = None
        if args.num_examples:
            from tokenizers import Tokenizer
            text_tokenizer = Tokenizer.from_file(str(args.tokenizer_dir / "tokenizer.json"))
        metrics = evaluate(
            tokenizer, merge, validation_loader, device=device,
            pad_token_id=pad_id, amp_enabled=amp_enabled,
            latent_weight=args.latent_weight, max_batches=args.eval_batches,
            text_tokenizer=text_tokenizer, num_examples=args.num_examples,
        )
        print(json.dumps({
            "event": "merge_stage_a_evaluation",
            "checkpoint": str(args.checkpoint),
            "device": str(device),
            "amp_bf16": amp_enabled,
            "metrics": metrics,
        }, ensure_ascii=False, indent=2))
        return 0

    args.run_dir.mkdir(parents=True, exist_ok=True)
    if any(args.run_dir.iterdir()):
        raise SystemExit(f"run directory is not empty: {args.run_dir}")
    config_record = {
        "stage": "A_contiguous_sentence_reconstruction_copy_preserving_v2",
        "tokenizer_checkpoint": str(args.tokenizer_checkpoint),
        "tokenizer_checkpoint_sha256": tokenizer_checkpoint_sha256,
        "sentence_metadata": sentence_metadata,
        "model": model_config,
        "training_args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    (args.run_dir / "config.json").write_text(
        json.dumps(config_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    optimizer = torch.optim.AdamW(
        merge.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    min_ratio = args.min_learning_rate / args.learning_rate

    def lr_scale(step: int) -> float:
        if args.warmup_steps and step <= args.warmup_steps:
            return max(step, 1) / args.warmup_steps
        progress = min(1.0, max(0.0, (step - args.warmup_steps) /
                                max(args.schedule_steps - args.warmup_steps, 1)))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    iterator = iter(train_loader)
    pair_generator = torch.Generator().manual_seed(args.seed + 1009)
    metrics_path = args.run_dir / "metrics.jsonl"
    tokenizer.eval()

    # Evaluate and checkpoint the exact copy-preserving initialization before
    # any optimizer update. This is the explicit Stage-A concatenation control
    # and guarantees that training cannot erase the best identity baseline.
    initial_metrics = evaluate(
        tokenizer, merge, validation_loader, device=device,
        pad_token_id=pad_id, amp_enabled=amp_enabled,
        latent_weight=args.latent_weight, max_batches=args.eval_batches,
    )
    best_ce = float(initial_metrics["val_ce"])
    initial_record = {
        "event": "validation",
        "global_step": 0,
        "checkpoint_kind": "identity_initialization",
        **initial_metrics,
    }
    metrics_path.write_text(
        json.dumps(initial_record, ensure_ascii=False) + "\\n",
        encoding="utf-8",
    )
    save_checkpoint(
        args.run_dir / "checkpoints" / "initial.pt", merge,
        step=0, best_ce=best_ce, args=args,
        tokenizer_checkpoint_sha256=tokenizer_checkpoint_sha256,
        model_config=model_config,
    )
    save_checkpoint(
        args.run_dir / "checkpoints" / "best.pt", merge,
        step=0, best_ce=best_ce, args=args,
        tokenizer_checkpoint_sha256=tokenizer_checkpoint_sha256,
        model_config=model_config,
    )
    save_checkpoint(
        args.run_dir / "checkpoints" / "latest.pt", merge,
        step=0, best_ce=best_ce, args=args,
        tokenizer_checkpoint_sha256=tokenizer_checkpoint_sha256,
        model_config=model_config,
    )
    print(
        f"[Merge/A val] step=0 CE={initial_metrics['val_ce']:.6f} "
        f"token_acc={initial_metrics['val_token_accuracy']:.3%} "
        f"exact={initial_metrics['val_exact_sequence_accuracy']:.3%} "
        f"concat_ce={initial_metrics['concat_baseline_ce']:.6f} "
        f"concat_acc={initial_metrics['concat_baseline_token_accuracy']:.3%} "
        f"full_ce={initial_metrics['full_context_baseline_ce']:.6f}"
    )
    merge.train()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total_values, text_values, latent_values = [], [], []
        for _ in range(args.grad_accum_steps):
            try:
                targets = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                targets = next(iterator)
            targets = targets.to(device, non_blocking=True)
            outputs = forward_batch(
                tokenizer, merge, targets,
                pad_token_id=pad_id,
                latent_weight=args.latent_weight,
                amp_enabled=amp_enabled,
                device=device,
                pair_generator=pair_generator,
                deterministic_split=False,
            )
            (outputs["loss"] / args.grad_accum_steps).backward()
            total_values.append(float(outputs["loss"].detach().item()))
            text_values.append(float(outputs["text_loss"].item()))
            latent_values.append(float(outputs["latent_loss"].item()))

        torch.nn.utils.clip_grad_norm_(merge.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()

        if step % args.log_steps == 0 or step == 1:
            record = {
                "event": "train",
                "global_step": step,
                "loss": sum(total_values) / len(total_values),
                "reconstruction_ce": sum(text_values) / len(text_values),
                "latent_alignment_loss": sum(latent_values) / len(latent_values),
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(
                f"[Merge/A] step={step} loss={record['loss']:.5f} "
                f"CE={record['reconstruction_ce']:.5f} "
                f"latent={record['latent_alignment_loss']:.5f}"
            )

        if step % args.eval_steps == 0 or step == args.steps:
            metrics = evaluate(
                tokenizer, merge, validation_loader, device=device,
                pad_token_id=pad_id, amp_enabled=amp_enabled,
                latent_weight=args.latent_weight, max_batches=args.eval_batches,
            )
            record = {"event": "validation", "global_step": step, **metrics}
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(
                f"[Merge/A val] step={step} CE={metrics['val_ce']:.6f} "
                f"token_acc={metrics['val_token_accuracy']:.3%} "
                f"exact={metrics['val_exact_sequence_accuracy']:.3%} "
                f"latent={metrics['val_latent_loss']:.5f} "
                f"concat_ce={metrics['concat_baseline_ce']:.6f} "
                f"concat_acc={metrics['concat_baseline_token_accuracy']:.3%} "
                f"full_ce={metrics['full_context_baseline_ce']:.6f}"
            )
            save_checkpoint(
                args.run_dir / "checkpoints" / "latest.pt", merge,
                step=step, best_ce=best_ce, args=args,
                tokenizer_checkpoint_sha256=tokenizer_checkpoint_sha256,
                model_config=model_config,
            )
            if metrics["val_ce"] < best_ce:
                best_ce = metrics["val_ce"]
                save_checkpoint(
                    args.run_dir / "checkpoints" / "best.pt", merge,
                    step=step, best_ce=best_ce, args=args,
                    tokenizer_checkpoint_sha256=tokenizer_checkpoint_sha256,
                    model_config=model_config,
                )
            merge.train()
            tokenizer.eval()

    if not (args.run_dir / "checkpoints" / "best.pt").is_file():
        raise RuntimeError("training did not save a best Merge checkpoint")
    print(f"completed Merge Stage A: {args.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
