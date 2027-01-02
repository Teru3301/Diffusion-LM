#!/usr/bin/env python3
"""Train a Perceiver bottleneck to merge two full-length Fourier memories.

Each source chunk is encoded independently by a frozen Fourier Channels
tokenizer. The merge model reads up to 2 * context_length latent vectors and
compresses them to context_length vectors. A separate bidirectional text probe
then reconstructs the concatenation of both source chunks (up to 256 tokens
for the current 128-token tokenizer). The probe is experimental and is not the
CDLM Diffusion Decoder.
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
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cdlm.merge.data import SentenceSequenceDataset, collate_sentence_batch
from cdlm.merge.perceiver import PerceiverMemoryMerge
from cdlm.merge.readout import MergeTextReadout
from cdlm.ncm_tokenizer.config import NCMTokenizerConfig
from cdlm.ncm_tokenizer.fourier import FourierTokenizer


def pack_sentence_row_indices(
    lengths: list[int],
    context_length: int,
    group_ids: list[int] | None = None,
) -> list[list[int]]:
    """Pack adjacent sentence rows without crossing article boundaries."""
    if context_length <= 0:
        raise ValueError("context_length must be positive")
    if group_ids is not None and len(group_ids) != len(lengths):
        raise ValueError("group_ids must contain one ID per sentence row")
    chunks: list[list[int]] = []
    current: list[int] = []
    current_length = 0
    current_group: int | None = None
    for row_index, length in enumerate(lengths):
        if length <= 0 or length > context_length:
            raise ValueError(
                f"sentence row {row_index} has invalid length {length} "
                f"for context_length={context_length}"
            )
        group = int(group_ids[row_index]) if group_ids is not None else 0
        group_changed = bool(current) and group != current_group
        budget_exceeded = bool(current) and current_length + length > context_length
        if group_changed or budget_exceeded:
            chunks.append(current)
            current = []
            current_length = 0
        if not current:
            current_group = group
        current.append(row_index)
        current_length += length
    if current:
        chunks.append(current)
    return chunks


class PackedSentenceChunkPairDataset(Dataset):
    """Pair consecutive near-full chunks, each packed from adjacent sentences.

    Source sentence rows are already ordered within the article-level split.
    We greedily pack multiple sentence rows into each 128-token side so that
    training pairs usually exercise the actual 128+128 -> 128 bottleneck,
    rather than training mostly on two short sentences whose total fits in
    the output budget.
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        *,
        context_length: int,
    ) -> None:
        self.sentences = SentenceSequenceDataset(data_dir, split)
        if self.sentences.group_ids is None:
            raise RuntimeError(
                f"{split} sentence dataset has no article group IDs; "
                "rebuild it with scripts/prepare_merge_sentences.py --overwrite"
            )
        lengths = [int(self.sentences.index[i, 1]) for i in range(len(self.sentences))]
        groups = [int(value) for value in self.sentences.group_ids]
        chunks = pack_sentence_row_indices(lengths, context_length, groups)

        chunks_by_group: dict[int, list[list[int]]] = {}
        for rows in chunks:
            group = groups[rows[0]]
            chunks_by_group.setdefault(group, []).append(rows)
        self.pairs: list[tuple[list[int], list[int]]] = []
        for group_chunks in chunks_by_group.values():
            # Pair sequential, non-overlapping chunks within the same article.
            for chunk_index in range(0, len(group_chunks) - 1, 2):
                self.pairs.append(
                    (group_chunks[chunk_index], group_chunks[chunk_index + 1])
                )
        if not self.pairs:
            raise RuntimeError(
                f"{split} split does not contain two packed chunks from one article; "
                "need longer articles or more source data"
            )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        left_indices, right_indices = self.pairs[index]
        left_rows = [self.sentences[row] for row in left_indices]
        right_rows = [self.sentences[row] for row in right_indices]
        left = torch.cat(left_rows, dim=0)
        right = torch.cat(right_rows, dim=0)
        return left, right


def collate_sentence_pairs(rows, *, pad_token_id: int, context_length: int):
    if not rows:
        raise ValueError("cannot collate an empty pair batch")
    left_rows = [pair[0] for pair in rows]
    right_rows = [pair[1] for pair in rows]
    left = collate_sentence_batch(
        left_rows, pad_token_id=pad_token_id, context_length=context_length
    )
    right = collate_sentence_batch(
        right_rows, pad_token_id=pad_token_id, context_length=context_length
    )
    targets = [torch.cat((a, b), dim=0) for a, b in zip(left_rows, right_rows)]
    target = torch.full(
        (len(rows), 2 * context_length), pad_token_id, dtype=torch.long
    )
    for row, tokens in enumerate(targets):
        if tokens.numel() > 2 * context_length:
            raise RuntimeError("paired target exceeds the 2x context budget")
        target[row, : tokens.numel()] = tokens
    return left, right, target


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("data/ncm-wikipedia-ru-128"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/merge-sentences-128"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/merge-perceiver-256"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2000, help="optimizer updates")
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=0, help="0 evaluates the full validation split")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--concat-baseline-weight", type=float, default=0.25, help="train the shared readout on the uncompressed 2x stream as a control")
    parser.add_argument("--commitment-weight", type=float, default=0.1, help="weight for the frozen Fourier PQ commitment loss")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--input-layers", type=int, default=1)
    parser.add_argument("--perceiver-layers", type=int, default=2)
    parser.add_argument("--readout-layers", type=int, default=2)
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
        "readout-layers": args.readout_layers,
        "num-heads": args.num_heads,
        "ffn-multiplier": args.ffn_multiplier,
    }
    for name, value in positive.items():
        if value <= 0:
            parser.error(f"--{name} must be positive")
    if min(args.num_workers, args.warmup_steps, args.eval_batches) < 0:
        parser.error("workers, warmup, and eval-batches must be non-negative")
    if args.learning_rate <= 0 or args.min_learning_rate < 0 or args.min_learning_rate >= args.learning_rate:
        parser.error("invalid learning-rate settings")
    if args.weight_decay < 0 or args.max_grad_norm <= 0:
        parser.error("invalid weight decay or gradient norm")
    if args.concat_baseline_weight < 0 or args.commitment_weight < 0:
        parser.error("baseline and commitment weights must be non-negative")
    if not 0 <= args.dropout < 1:
        parser.error("--dropout must be in [0, 1)")
    if args.eval_only and args.checkpoint is None:
        parser.error("--eval-only requires --checkpoint")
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
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_frozen_tokenizer(args, sentence_metadata: dict[str, Any], device: torch.device):
    source_dir = args.tokenizer_dir
    metadata_path = source_dir / "metadata.json"
    tokenizer_path = source_dir / "tokenizer.json"
    if not metadata_path.is_file() or not tokenizer_path.is_file():
        raise FileNotFoundError("tokenizer-dir must contain metadata.json and tokenizer.json")
    source_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if sha256_file(tokenizer_path) != sentence_metadata["source_tokenizer_sha256"]:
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
        raise RuntimeError("sentence data context length differs from Fourier checkpoint")
    if config.vocab_size != int(sentence_metadata["vocab_size"]):
        raise RuntimeError("sentence data vocabulary differs from Fourier checkpoint")
    if config.pad_token_id != int(sentence_metadata["token_ids"]["[PAD]"]):
        raise RuntimeError("sentence data PAD ID differs from Fourier checkpoint")

    quantizer = checkpoint["quantizer"]
    tokenizer = FourierTokenizer(
        config,
        mode="channels",
        num_subspaces=int(quantizer["num_subspaces"]),
        codebook_size=int(quantizer["codebook_size"]),
        ema_decay=float(quantizer["ema_decay"]),
        ema_epsilon=float(quantizer["ema_epsilon"]),
        restart_threshold=float(quantizer["restart_threshold"]),
    )
    tokenizer.load_state_dict(checkpoint["model"], strict=True)
    for parameter in tokenizer.parameters():
        parameter.requires_grad_(False)
    tokenizer.to(device).eval()
    return tokenizer, config


def build_concat_baseline(
    memory: torch.Tensor,
    chunk: torch.Tensor,
    memory_mask: torch.Tensor,
    chunk_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, slots, dim = memory.shape
    combined = memory.new_zeros((batch, 2 * slots, dim))
    lengths = memory_mask.sum(dim=1) + chunk_mask.sum(dim=1)
    positions = torch.arange(2 * slots, device=memory.device).unsqueeze(0)
    combined_mask = positions < lengths.unsqueeze(1)
    for row in range(batch):
        left_count = int(memory_mask[row].sum().item())
        right_count = int(chunk_mask[row].sum().item())
        combined[row, :left_count] = memory[row, :left_count]
        combined[row, left_count:left_count + right_count] = chunk[row, :right_count]
    return combined, combined_mask


def forward_batch(
    tokenizer: FourierTokenizer,
    merge: PerceiverMemoryMerge,
    readout: MergeTextReadout,
    left_ids: torch.Tensor,
    right_ids: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    pad_token_id: int,
    device: torch.device,
    amp_enabled: bool,
    include_concat_baseline: bool = False,
    concat_baseline_weight: float = 0.0,
    commitment_weight: float = 0.0,
):
    left_mask = left_ids.ne(pad_token_id)
    right_mask = right_ids.ne(pad_token_id)
    target_mask = target_ids.ne(pad_token_id)

    with torch.no_grad():
        _, left_latents = tokenizer.encode_latents(left_ids, left_mask)
        _, right_latents = tokenizer.encode_latents(right_ids, right_mask)

    with autocast_context(device, amp_enabled):
        merged = merge(
            left_latents.float(),
            right_latents.float(),
            left_mask,
            right_mask,
        )
        # Preserve the selected S interface: every Merge output is passed back
        # through the frozen Fourier Channels PQ codebooks before readout.
        quantized_latents, output_indices, commitment = tokenizer.quantize_latents(
            merged.memory, merged.valid_mask
        )
        logits = readout(quantized_latents, merged.valid_mask, target_mask)
        merge_loss = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            target_ids.reshape(-1),
            ignore_index=pad_token_id,
        )

        baseline_logits = None
        baseline_loss = merge_loss.detach() * 0.0
        if include_concat_baseline:
            concat_latents, concat_mask = build_concat_baseline(
                left_latents.float(),
                right_latents.float(),
                left_mask,
                right_mask,
            )
            baseline_logits = readout(concat_latents, concat_mask, target_mask)
            baseline_loss = F.cross_entropy(
                baseline_logits.float().reshape(-1, baseline_logits.shape[-1]),
                target_ids.reshape(-1),
                ignore_index=pad_token_id,
            )

        loss = (
            merge_loss
            + commitment_weight * commitment
            + concat_baseline_weight * baseline_loss
        )

    return {
        "loss": loss,
        "merge_loss": merge_loss.detach(),
        "commitment_loss": commitment.detach(),
        "baseline_loss": baseline_loss.detach(),
        "logits": logits,
        "indices": output_indices,
        "target_mask": target_mask,
        "merged_mask": merged.valid_mask,
        "baseline_logits": baseline_logits,
    }


@torch.no_grad()
def evaluate(
    tokenizer: FourierTokenizer,
    merge: PerceiverMemoryMerge,
    readout: MergeTextReadout,
    loader: DataLoader,
    *,
    device: torch.device,
    pad_token_id: int,
    amp_enabled: bool,
    max_batches: int,
):
    merge.eval()
    readout.eval()
    loss_sum = baseline_loss_sum = 0.0
    correct = baseline_correct = valid_tokens = 0
    exact = baseline_exact = valid_sequences = 0
    batches = 0

    for batch_index, (left_ids, right_ids, target_ids) in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        left_ids = left_ids.to(device, non_blocking=True)
        right_ids = right_ids.to(device, non_blocking=True)
        target_ids = target_ids.to(device, non_blocking=True)
        outputs = forward_batch(
            tokenizer,
            merge,
            readout,
            left_ids,
            right_ids,
            target_ids,
            pad_token_id=pad_token_id,
            device=device,
            amp_enabled=amp_enabled,
            include_concat_baseline=True,
            concat_baseline_weight=0.0,
            commitment_weight=0.0,
        )
        mask = outputs["target_mask"]
        token_count = int(mask.sum().item())
        nonempty = mask.any(dim=1)
        predictions = outputs["logits"].argmax(dim=-1)
        baseline_predictions = outputs["baseline_logits"].argmax(dim=-1)

        loss_sum += float(outputs["merge_loss"].item()) * token_count
        correct += int((predictions.eq(target_ids) & mask).sum().item())
        exact += int(((predictions.eq(target_ids) | ~mask).all(dim=1) & nonempty).sum().item())

        baseline_ce = F.cross_entropy(
            outputs["baseline_logits"].float().reshape(-1, outputs["baseline_logits"].shape[-1]),
            target_ids.reshape(-1),
            ignore_index=pad_token_id,
        )
        baseline_loss_sum += float(baseline_ce.item()) * token_count
        baseline_correct += int((baseline_predictions.eq(target_ids) & mask).sum().item())
        baseline_exact += int(
            ((baseline_predictions.eq(target_ids) | ~mask).all(dim=1) & nonempty).sum().item()
        )

        valid_tokens += token_count
        valid_sequences += int(nonempty.sum().item())
        batches += 1

    if valid_tokens == 0:
        raise RuntimeError("validation split contains no eligible paired tokens")
    return {
        "val_ce": loss_sum / valid_tokens,
        "val_token_accuracy": correct / valid_tokens,
        "val_exact_sequence_accuracy": exact / max(valid_sequences, 1),
        "concat_baseline_ce": baseline_loss_sum / valid_tokens,
        "concat_baseline_token_accuracy": baseline_correct / valid_tokens,
        "concat_baseline_exact_sequence_accuracy": baseline_exact / max(valid_sequences, 1),
        "valid_tokens": valid_tokens,
        "valid_sequences": valid_sequences,
        "batches_evaluated": batches,
    }


def save_checkpoint(
    path: Path,
    merge: PerceiverMemoryMerge,
    readout: MergeTextReadout,
    *,
    step: int,
    best_ce: float,
    model_config: dict[str, Any],
    readout_config: dict[str, Any],
    tokenizer_checkpoint: Path,
    tokenizer_checkpoint_sha256: str,
    data_metadata: dict[str, Any],
    args,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "perceiver_merge_dual_256_v1",
        "architecture_version": 1,
        "merge_model": {key: value.detach().cpu() for key, value in merge.state_dict().items()},
        "readout_model": {key: value.detach().cpu() for key, value in readout.state_dict().items()},
        "model_config": model_config,
        "readout_config": readout_config,
        "global_step": int(step),
        "best_validation_ce": float(best_ce),
        "tokenizer_checkpoint": str(tokenizer_checkpoint),
        "tokenizer_checkpoint_sha256": tokenizer_checkpoint_sha256,
        "data_metadata": data_metadata,
        "training_args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "input_contract": {
            "memory_shape": "[B, context_length, embed_dim]",
            "chunk_shape": "[B, context_length, embed_dim]",
            "maximum_combined_input_length": "2 * context_length",
            "output_shape": "[B, context_length, embed_dim]",
            "target_length": "up to 2 * context_length tokens",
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
    context_length = tokenizer_config.context_length
    pad_id = tokenizer_config.pad_token_id
    tokenizer_checkpoint_sha256 = sha256_file(args.tokenizer_checkpoint)

    collate = lambda rows: collate_sentence_pairs(
        rows, pad_token_id=pad_id, context_length=context_length
    )
    train_data = PackedSentenceChunkPairDataset(
        args.data_dir, "train", context_length=context_length
    )
    validation_data = PackedSentenceChunkPairDataset(
        args.data_dir, "validation", context_length=context_length
    )
    print(
        f"[Merge/Perceiver] packed pairs: train={len(train_data):,}, "
        f"validation={len(validation_data):,}; each side <= {context_length}, "
        f"target <= {2 * context_length}; article boundaries preserved"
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

    model_config = {
        "embed_dim": tokenizer_config.embed_dim,
        "slots": context_length,
        "input_layers": args.input_layers,
        "perceiver_layers": args.perceiver_layers,
        "num_heads": args.num_heads,
        "ffn_multiplier": args.ffn_multiplier,
        "dropout": args.dropout,
    }
    readout_config = {
        "embed_dim": tokenizer_config.embed_dim,
        "vocab_size": tokenizer_config.vocab_size,
        "max_output_length": 2 * context_length,
        "num_layers": args.readout_layers,
        "num_heads": args.num_heads,
        "ffn_multiplier": args.ffn_multiplier,
        "dropout": args.dropout,
    }
    merge = PerceiverMemoryMerge(**model_config).to(device)
    readout = MergeTextReadout(**readout_config).to(device)

    if args.eval_only:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint.get("stage") != "perceiver_merge_dual_256_v1":
            raise RuntimeError("checkpoint is not a Perceiver dual-input Merge checkpoint")
        if checkpoint.get("tokenizer_checkpoint_sha256") != tokenizer_checkpoint_sha256:
            raise RuntimeError("checkpoint uses a different Fourier tokenizer checkpoint")
        model_config = checkpoint["model_config"]
        readout_config = checkpoint["readout_config"]
        merge = PerceiverMemoryMerge(**model_config).to(device)
        readout = MergeTextReadout(**readout_config).to(device)
        merge.load_state_dict(checkpoint["merge_model"], strict=True)
        readout.load_state_dict(checkpoint["readout_model"], strict=True)
        metrics = evaluate(
            tokenizer, merge, readout, validation_loader,
            device=device, pad_token_id=pad_id,
            amp_enabled=amp_enabled, max_batches=args.eval_batches,
        )
        print(json.dumps({
            "event": "perceiver_merge_evaluation",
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
        "stage": "perceiver_merge_dual_256_v1",
        "model": model_config,
        "readout": readout_config,
        "tokenizer_checkpoint": str(args.tokenizer_checkpoint),
        "tokenizer_checkpoint_sha256": tokenizer_checkpoint_sha256,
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
        list(merge.parameters()) + list(readout.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    def lr_lambda(step: int) -> float:
        if args.warmup_steps and step < args.warmup_steps:
            return float(step + 1) / float(args.warmup_steps)
        progress = (step - args.warmup_steps) / max(args.steps - args.warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        min_ratio = args.min_learning_rate / args.learning_rate
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    metrics_path = args.run_dir / "metrics.jsonl"
    train_iter = iter(train_loader)
    best_ce = float("inf")

    merge.train()
    readout.train()
    tokenizer.eval()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        for _ in range(args.grad_accum_steps):
            try:
                left_ids, right_ids, target_ids = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                left_ids, right_ids, target_ids = next(train_iter)

            left_ids = left_ids.to(device, non_blocking=True)
            right_ids = right_ids.to(device, non_blocking=True)
            target_ids = target_ids.to(device, non_blocking=True)
            outputs = forward_batch(
                tokenizer,
                merge,
                readout,
                left_ids,
                right_ids,
                target_ids,
                pad_token_id=pad_id,
                device=device,
                amp_enabled=amp_enabled,
                include_concat_baseline=True,
                concat_baseline_weight=args.concat_baseline_weight,
                commitment_weight=args.commitment_weight,
            )
            loss = outputs["loss"] / args.grad_accum_steps
            loss.backward()
            accumulated_loss += float(outputs["loss"].detach().item())

        grad_norm = nn.utils.clip_grad_norm_(
            list(merge.parameters()) + list(readout.parameters()),
            args.max_grad_norm,
        )
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 25 == 0:
            print(
                f"[Merge/Perceiver] step={step} "
                f"loss={accumulated_loss / args.grad_accum_steps:.6f} "
                f"grad_norm={float(grad_norm):.4f} "
                f"lr={scheduler.get_last_lr()[0]:.3e}"
            )

        if step % args.eval_steps == 0 or step == args.steps:
            metrics = evaluate(
                tokenizer, merge, readout, validation_loader,
                device=device, pad_token_id=pad_id,
                amp_enabled=amp_enabled, max_batches=args.eval_batches,
            )
            record = {
                "event": "validation",
                "global_step": step,
                "metrics": metrics,
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps(record, ensure_ascii=False))
            validation_ce = float(metrics["val_ce"])
            if validation_ce < best_ce:
                best_ce = validation_ce
                save_checkpoint(
                    args.run_dir / "checkpoints" / "best.pt",
                    merge, readout,
                    step=step, best_ce=best_ce,
                    model_config=model_config,
                    readout_config=readout_config,
                    tokenizer_checkpoint=args.tokenizer_checkpoint,
                    tokenizer_checkpoint_sha256=tokenizer_checkpoint_sha256,
                    data_metadata=data_metadata,
                    args=args,
                )
            save_checkpoint(
                args.run_dir / "checkpoints" / "latest.pt",
                merge, readout,
                step=step, best_ce=best_ce,
                model_config=model_config,
                readout_config=readout_config,
                tokenizer_checkpoint=args.tokenizer_checkpoint,
                tokenizer_checkpoint_sha256=tokenizer_checkpoint_sha256,
                data_metadata=data_metadata,
                args=args,
            )
            merge.train()
            readout.train()

    print(f"completed Perceiver Merge training: {args.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
