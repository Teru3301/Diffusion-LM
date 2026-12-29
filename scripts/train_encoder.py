#!/usr/bin/env python3
"""Train the CDLM residual encoder using its per-prefix diagnostic objective."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdlm.encoder import EncoderConfig, ResidualNCMEncoder, diagnostic_reconstruction_loss


class BinaryTokenDataset(Dataset):
    """Memory-mapped fixed-length token rows created by prepare_encoder_data.py."""

    def __init__(self, path: str | Path, *, sequence_length: int, expected_rows: int):
        self.path = Path(path)
        row_bytes = sequence_length * np.dtype(np.int32).itemsize
        file_bytes = self.path.stat().st_size
        if row_bytes == 0 or file_bytes % row_bytes:
            raise ValueError(f"{self.path} has an invalid byte size for sequence_length={sequence_length}")
        actual_rows = file_bytes // row_bytes
        if actual_rows != expected_rows:
            raise ValueError(
                f"{self.path} contains {actual_rows} rows, metadata says {expected_rows}"
            )
        if actual_rows == 0:
            raise ValueError(f"{self.path} is empty")
        self.sequence_length = sequence_length
        self.row_count = actual_rows
        self.data = np.memmap(
            self.path, mode="r", dtype=np.int32, shape=(actual_rows, sequence_length)
        )

    def __len__(self) -> int:
        return self.row_count

    def __getitem__(self, index: int) -> torch.Tensor:
        # Copy to writable int64 memory before handing the row to PyTorch.
        return torch.from_numpy(np.asarray(self.data[index], dtype=np.int64).copy())


def parse_latent_counts(value: str) -> tuple[int, ...]:
    try:
        counts = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("latent counts must be comma-separated integers") from exc
    if not counts or any(count <= 0 for count in counts):
        raise argparse.ArgumentTypeError("latent counts must be positive comma-separated integers")
    if any(left >= right for left, right in zip(counts, counts[1:])):
        raise argparse.ArgumentTypeError("latent counts must increase from coarse to fine")
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/encoder-wikipedia-ru"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/encoder-wikipedia-ru"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=2_000, help="0 means no optimizer-step cap")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--feature-loss-weight",
        type=float,
        default=0.0,
        help="Weight for normalized cumulative-feature reconstruction loss; 0 disables it.",
    )
    parser.add_argument("--log-steps", type=int, default=25)
    parser.add_argument("--eval-steps", type=int, default=250)
    parser.add_argument("--save-steps", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--input-layers", type=int, default=4)
    parser.add_argument("--level-layers", type=int, default=1)
    parser.add_argument("--diagnostic-layers", type=int, default=2)
    parser.add_argument("--dim-feedforward", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--latent-counts", type=parse_latent_counts, default=(4, 12, 32, 80))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Warm-start model weights from a checkpoint without restoring optimizer/scheduler state.",
    )
    args = parser.parse_args()

    positive = {
        "batch-size": args.batch_size,
        "grad-accum-steps": args.grad_accum_steps,
        "epochs": args.epochs,
        "log-steps": args.log_steps,
        "eval-steps": args.eval_steps,
        "save-steps": args.save_steps,
        "eval-batches": args.eval_batches,
        "d-model": args.d_model,
        "n-heads": args.n_heads,
        "input-layers": args.input_layers,
        "level-layers": args.level_layers,
        "diagnostic-layers": args.diagnostic_layers,
        "dim-feedforward": args.dim_feedforward,
    }
    for name, value in positive.items():
        if value <= 0:
            parser.error(f"--{name} must be positive")
    if args.resume is not None and args.init_from is not None:
        parser.error("--resume and --init-from are mutually exclusive")
    if args.max_steps < 0:
        parser.error("--max-steps must be non-negative")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("learning rate must be positive and weight decay non-negative")
    if not 0.0 <= args.warmup_ratio < 1.0:
        parser.error("--warmup-ratio must be in [0, 1)")
    if args.max_grad_norm <= 0:
        parser.error("--max-grad-norm must be positive")
    if not math.isfinite(args.feature_loss_weight) or args.feature_loss_weight < 0:
        parser.error("--feature-loss-weight must be finite and non-negative")
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def autocast_context(device: torch.device, enabled: bool):
    if enabled:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    from contextlib import nullcontext

    return nullcontext()


@torch.inference_mode()
def evaluate(
    model: ResidualNCMEncoder,
    loader: DataLoader,
    *,
    device: torch.device,
    pad_token_id: int,
    amp_enabled: bool,
    max_batches: int,
    feature_loss_weight: float = 0.0,
    feature_loss_scope: str = "all",
) -> dict[str, float]:
    model.eval()
    level_loss_sums: list[float] | None = None
    level_correct: list[int] | None = None
    residual_square_sums: list[float] | None = None
    target_energy_sum = 0.0
    feature_element_count = 0
    token_count = 0

    for batch_index, input_ids in enumerate(loader):
        if batch_index >= max_batches:
            break
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = input_ids.ne(pad_token_id)
        valid_tokens = int(attention_mask.sum().item())
        if valid_tokens == 0:
            continue

        with autocast_context(device, amp_enabled):
            output = model(input_ids, attention_mask)
            losses = diagnostic_reconstruction_loss(
                output,
                input_ids,
                attention_mask,
                feature_loss_weight=feature_loss_weight,
                feature_loss_scope=feature_loss_scope,
            )

        if level_loss_sums is None:
            level_count = len(losses.per_level)
            level_loss_sums = [0.0] * level_count
            level_correct = [0] * level_count
            residual_square_sums = [0.0] * level_count
        token_count += valid_tokens

        valid_feature_mask = attention_mask.unsqueeze(-1).to(dtype=torch.float32)
        target_features = output.initial_features.float()
        target_energy_sum += float(
            (target_features.square() * valid_feature_mask).sum().item()
        )
        feature_element_count += valid_tokens * target_features.size(-1)

        for level_index, (loss, logits, cumulative) in enumerate(
            zip(losses.per_level, output.diagnostic_logits, output.cumulative_representations)
        ):
            level_loss_sums[level_index] += float(loss.item()) * valid_tokens
            predictions = logits.argmax(dim=-1)
            correct = predictions.eq(input_ids) & attention_mask
            level_correct[level_index] += int(correct.sum().item())

            residual = target_features - cumulative.float()
            residual_square_sums[level_index] += float(
                (residual.square() * valid_feature_mask).sum().item()
            )

    if (
        not token_count
        or level_loss_sums is None
        or level_correct is None
        or residual_square_sums is None
    ):
        raise RuntimeError("Validation loader yielded no non-padding tokens")

    metrics: dict[str, float] = {}
    per_level_losses = []
    per_level_feature_errors = []
    for index, (loss_sum, correct_count, residual_square_sum) in enumerate(
        zip(level_loss_sums, level_correct, residual_square_sums), 1
    ):
        loss_value = loss_sum / token_count
        accuracy = correct_count / token_count
        feature_error = residual_square_sum / max(target_energy_sum, 1e-8)
        residual_rms = math.sqrt(
            residual_square_sum / max(feature_element_count, 1)
        )
        metrics[f"level_{index}_ce"] = loss_value
        metrics[f"level_{index}_token_accuracy"] = accuracy
        metrics[f"level_{index}_feature_rel_mse"] = feature_error
        metrics[f"level_{index}_residual_rms"] = residual_rms
        per_level_losses.append(loss_value)
        per_level_feature_errors.append(feature_error)

    metrics["val_loss"] = sum(per_level_losses) / len(per_level_losses)
    metrics["val_feature_reconstruction"] = (
        per_level_feature_errors[-1]
        if feature_loss_scope == "final"
        else sum(per_level_feature_errors) / len(per_level_feature_errors)
    )
    metrics["feature_loss_scope"] = feature_loss_scope
    metrics["val_objective"] = (
        metrics["val_loss"]
        + feature_loss_weight * metrics["val_feature_reconstruction"]
    )
    metrics["feature_loss_weight"] = feature_loss_weight
    metrics["validation_tokens"] = float(token_count)
    return metrics

def write_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_checkpoint(
    path: Path,
    *,
    model: ResidualNCMEncoder,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    config: EncoderConfig,
    global_step: int,
    next_epoch: int,
    next_batch: int,
    best_validation_loss: float,
    args: argparse.Namespace,
    data_metadata: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "config": asdict(config),
        "global_step": global_step,
        "epoch": next_epoch,
        "batch_in_epoch": next_batch,
        "best_validation_loss": best_validation_loss,
        "feature_loss_weight": args.feature_loss_weight,
        "feature_loss_scope": args.feature_loss_scope,
        "seed": args.seed,
        "data_metadata": data_metadata,
    }
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def main() -> int:
    args = parse_args()
    set_seed(args.seed)

    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise SystemExit(
            f"Missing {metadata_path}. Run scripts/prepare_encoder_data.py first."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    sequence_length = int(metadata["sequence_length"])
    vocab_size = int(metadata["vocab_size"])
    pad_token_id = int(metadata["token_ids"]["[PAD]"])

    train_dataset = BinaryTokenDataset(
        args.data_dir / "train.bin",
        sequence_length=sequence_length,
        expected_rows=int(metadata["train_chunks"]),
    )
    validation_dataset = BinaryTokenDataset(
        args.data_dir / "validation.bin",
        sequence_length=sequence_length,
        expected_rows=int(metadata["validation_chunks"]),
    )

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested, but CUDA is unavailable")
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    amp_enabled = args.amp == "bf16" and device.type == "cuda"
    if amp_enabled and not torch.cuda.is_bf16_supported():
        raise SystemExit("BF16 was requested, but this CUDA device does not report BF16 support")
    if args.amp == "bf16" and device.type != "cuda":
        print("BF16 autocast is CUDA-only; continuing without autocast.")

    config = EncoderConfig(
        vocab_size=vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        input_layers=args.input_layers,
        level_layers=args.level_layers,
        diagnostic_layers=args.diagnostic_layers,
        dim_feedforward=args.dim_feedforward,
        max_seq_len=sequence_length,
        latent_counts=args.latent_counts,
        dropout=args.dropout,
        pad_token_id=pad_token_id,
    )
    model = ResidualNCMEncoder(config).to(device)
    if args.init_from is not None:
        if not args.init_from.is_file():
            raise SystemExit(f"Initialization checkpoint not found: {args.init_from}")
        initialization_checkpoint = torch.load(
            args.init_from, map_location=device, weights_only=False
        )
        if initialization_checkpoint.get("config") != asdict(config):
            raise SystemExit(
                "Initialization checkpoint model configuration does not match "
                "the current CLI/data configuration."
            )
        missing_keys, unexpected_keys = model.load_state_dict(
            initialization_checkpoint["model"], strict=False
        )
        allowed_missing = {
            name
            for name in model.state_dict()
            if ".read_query_norm." in name or ".write_query_norm." in name
        }
        if unexpected_keys or not set(missing_keys).issubset(allowed_missing):
            raise SystemExit(
                "Initialization checkpoint is incompatible. "
                f"Missing keys: {missing_keys}; unexpected keys: {unexpected_keys}"
            )
        print(
            f"Warm-started model weights from {args.init_from}; "
            f"new query-normalization parameters use their default initialization."
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )

    def make_train_loader(epoch: int) -> DataLoader:
        generator = torch.Generator()
        generator.manual_seed(args.seed + epoch)
        return DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            drop_last=False,
        )

    batches_per_epoch = math.ceil(len(train_dataset) / args.batch_size)
    updates_per_epoch = math.ceil(batches_per_epoch / args.grad_accum_steps)
    planned_steps = updates_per_epoch * args.epochs
    total_steps = min(args.max_steps, planned_steps) if args.max_steps else planned_steps
    warmup_steps = int(total_steps * args.warmup_ratio)

    def learning_rate_scale(current_step: int) -> float:
        if warmup_steps and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, (current_step - warmup_steps) / decay_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_scale)

    global_step = 0
    start_epoch = 0
    resume_batch = 0
    best_validation_loss = math.inf

    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint.get("config") != asdict(config):
            raise SystemExit(
                "Checkpoint model configuration does not match the current CLI/data configuration."
            )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        global_step = int(checkpoint["global_step"])
        start_epoch = int(checkpoint["epoch"])
        resume_batch = int(checkpoint.get("batch_in_epoch", 0))
        checkpoint_feature_weight = float(checkpoint.get("feature_loss_weight", 0.0))
        checkpoint_feature_scope = checkpoint.get("feature_loss_scope", "all")
        if checkpoint_feature_scope != args.feature_loss_scope:
            raise SystemExit(
                "Cannot --resume with a different --feature-loss-scope; use --init-from "
                "to start a new controlled experiment with a fresh optimizer/scheduler."
            )
        if not math.isclose(checkpoint_feature_weight, args.feature_loss_weight, rel_tol=0.0, abs_tol=1e-12):
            raise SystemExit(
                "Cannot --resume with a different --feature-loss-weight; use --init-from "
                "to start a new controlled experiment with a fresh optimizer/scheduler."
            )
        best_validation_loss = float(checkpoint.get("best_validation_loss", math.inf))
        print(
            f"Resumed {args.resume} at optimizer step {global_step}, "
            f"epoch {start_epoch + 1}, batch {resume_batch + 1}."
        )

    args.run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.run_dir / "checkpoints"
    log_path = args.run_dir / "metrics.jsonl"
    if start_epoch >= args.epochs and global_step < total_steps:
        raise SystemExit("Checkpoint epoch is beyond --epochs; increase --epochs to continue.")

    print(f"device: {device}; bf16 autocast: {amp_enabled}")
    print(
        f"data: {len(train_dataset):,} train chunks / "
        f"{len(validation_dataset):,} validation chunks; "
        f"vocab={vocab_size:,}; seq_len={sequence_length}"
    )
    print(
        f"model: d_model={config.d_model}; latent_counts={config.latent_counts}; "
        f"latent budget={config.total_latent_budget}"
    )
    print(
        f"effective batch size: {args.batch_size * args.grad_accum_steps}; "
        f"planned optimizer steps: {total_steps:,}; "
        f"feature loss: weight={args.feature_loss_weight:g}, scope={args.feature_loss_scope}"
    )

    stop_training = global_step >= total_steps

    for epoch in range(start_epoch, args.epochs):
        if stop_training:
            break
        train_loader = make_train_loader(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_losses: list[float] = []
        running_cross_entropies: list[float] = []
        running_feature_losses: list[float] = []
        last_batch_index = -1

        for batch_index, input_ids in enumerate(train_loader):
            last_batch_index = batch_index
            if epoch == start_epoch and batch_index < resume_batch:
                continue

            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = input_ids.ne(pad_token_id)
            with autocast_context(device, amp_enabled):
                output = model(input_ids, attention_mask)
                losses = diagnostic_reconstruction_loss(
                    output,
                    input_ids,
                    attention_mask,
                    feature_loss_weight=args.feature_loss_weight,
                    feature_loss_scope=args.feature_loss_scope,
                )

            window_start = (batch_index // args.grad_accum_steps) * args.grad_accum_steps
            window_size = min(
                args.grad_accum_steps, len(train_loader) - window_start
            )
            (losses.total / window_size).backward()
            running_losses.append(float(losses.total.detach().item()))
            running_cross_entropies.append(float(losses.cross_entropy.detach().item()))
            running_feature_losses.append(float(losses.feature_reconstruction.detach().item()))

            is_accumulation_boundary = (
                (batch_index + 1) % args.grad_accum_steps == 0
                or batch_index + 1 == len(train_loader)
            )
            if not is_accumulation_boundary:
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % args.log_steps == 0:
                record = {
                    "event": "train",
                    "step": global_step,
                    "epoch": epoch + 1,
                    "train_loss": sum(running_losses) / max(1, len(running_losses)),
                    "train_cross_entropy": sum(running_cross_entropies) / max(1, len(running_cross_entropies)),
                    "train_feature_reconstruction": sum(running_feature_losses) / max(1, len(running_feature_losses)),
                    "feature_loss_weight": args.feature_loss_weight,
                    "learning_rate": scheduler.get_last_lr()[0],
                }
                write_jsonl(log_path, record)
                print(json.dumps(record, ensure_ascii=False))
                running_losses.clear()
                running_cross_entropies.clear()
                running_feature_losses.clear()

            next_epoch = epoch + 1 if batch_index + 1 == len(train_loader) else epoch
            next_batch = 0 if next_epoch != epoch else batch_index + 1

            should_evaluate = global_step % args.eval_steps == 0
            should_save = global_step % args.save_steps == 0
            reached_limit = bool(args.max_steps and global_step >= args.max_steps)

            if should_evaluate or should_save or reached_limit:
                validation_loader = DataLoader(
                    validation_dataset,
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=0,
                    pin_memory=device.type == "cuda",
                )
                validation_metrics = evaluate(
                    model,
                    validation_loader,
                    device=device,
                    pad_token_id=pad_token_id,
                    amp_enabled=amp_enabled,
                    max_batches=args.eval_batches,
                    feature_loss_weight=args.feature_loss_weight,
                    feature_loss_scope=args.feature_loss_scope,
                )
                improved = validation_metrics["val_loss"] < best_validation_loss
                if improved:
                    best_validation_loss = validation_metrics["val_loss"]
                    save_checkpoint(
                        checkpoint_dir / "best.pt",
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        config=config,
                        global_step=global_step,
                        next_epoch=next_epoch,
                        next_batch=next_batch,
                        best_validation_loss=best_validation_loss,
                        args=args,
                        data_metadata=metadata,
                    )
                validation_record = {
                    "event": "validation",
                    "step": global_step,
                    "epoch": epoch + 1,
                    **validation_metrics,
                    "best_val_loss": best_validation_loss,
                }
                write_jsonl(log_path, validation_record)
                print(json.dumps(validation_record, ensure_ascii=False))
                save_checkpoint(
                    checkpoint_dir / "latest.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config=config,
                    global_step=global_step,
                    next_epoch=next_epoch,
                    next_batch=next_batch,
                    best_validation_loss=best_validation_loss,
                    args=args,
                    data_metadata=metadata,
                )

            if reached_limit:
                stop_training = True
                break

        if last_batch_index >= 0 and not stop_training:
            # Epoch-end checkpoint points to the next epoch, so resume will not
            # replay the final batches of this epoch.
            if global_step % args.eval_steps != 0:
                validation_loader = DataLoader(
                    validation_dataset,
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=0,
                    pin_memory=device.type == "cuda",
                )
                validation_metrics = evaluate(
                    model,
                    validation_loader,
                    device=device,
                    pad_token_id=pad_token_id,
                    amp_enabled=amp_enabled,
                    max_batches=args.eval_batches,
                    feature_loss_weight=args.feature_loss_weight,
                )
                improved = validation_metrics["val_loss"] < best_validation_loss
                if improved:
                    best_validation_loss = validation_metrics["val_loss"]
                    save_checkpoint(
                        checkpoint_dir / "best.pt",
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        config=config,
                        global_step=global_step,
                        next_epoch=epoch + 1,
                        next_batch=0,
                        best_validation_loss=best_validation_loss,
                        args=args,
                        data_metadata=metadata,
                    )
                validation_record = {
                    "event": "validation",
                    "step": global_step,
                    "epoch": epoch + 1,
                    **validation_metrics,
                    "best_val_loss": best_validation_loss,
                }
                write_jsonl(log_path, validation_record)
                print(json.dumps(validation_record, ensure_ascii=False))

            save_checkpoint(
                checkpoint_dir / "latest.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config=config,
                global_step=global_step,
                next_epoch=epoch + 1,
                next_batch=0,
                best_validation_loss=best_validation_loss,
                args=args,
                data_metadata=metadata,
            )

    if stop_training and global_step >= total_steps:
        print(f"Training stopped at configured optimizer-step limit: {global_step:,}.")
    else:
        print(f"Training completed after {global_step:,} optimizer steps.")
    print(f"Latest checkpoint: {checkpoint_dir / 'latest.pt'}")
    print(f"Best checkpoint: {checkpoint_dir / 'best.pt'}")
    print(f"Metrics: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
