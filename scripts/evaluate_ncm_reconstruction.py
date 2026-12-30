#!/usr/bin/env python3
"""Run aggregate NCM reconstruction metrics over a complete held-out split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdlm.ncm_tokenizer import NCMTokenizer, NCMTokenizerConfig
from scripts.train_ncm_tokenizer import TokenChunkDataset, choose_device, evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/ncm-russian-tokenizer-kmeans-5000/checkpoints/best.pt"),
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/ncm-wikipedia-ru"))
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="Maximum number of batches; 0 (default) evaluates the complete split.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.num_workers < 0 or args.max_batches < 0:
        parser.error(
            "--batch-size must be positive; --num-workers and --max-batches non-negative"
        )
    return args


def main() -> int:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise SystemExit(f"Missing dataset metadata: {metadata_path}")

    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = NCMTokenizerConfig.from_dict(checkpoint["config"])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    pad_id = int(metadata["token_ids"]["[PAD]"])
    if int(metadata["sequence_length"]) != config.context_length:
        raise SystemExit("Dataset sequence length does not match checkpoint configuration.")
    if int(metadata["vocab_size"]) != config.vocab_size:
        raise SystemExit("Dataset vocabulary does not match checkpoint configuration.")
    if pad_id != config.pad_token_id:
        raise SystemExit("Dataset PAD token ID does not match checkpoint configuration.")

    model = NCMTokenizer(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    amp_enabled = (
        args.amp == "bf16"
        and device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )
    if args.amp == "bf16" and device.type == "cuda" and not amp_enabled:
        print("BF16 is not supported by this GPU; continuing in FP32.", file=sys.stderr)

    dataset = TokenChunkDataset(
        args.data_dir / f"{args.split}.bin", config.context_length
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    metrics = evaluate(
        model=model,
        loader=loader,
        device=device,
        pad_token_id=pad_id,
        amp_enabled=amp_enabled,
        max_batches=args.max_batches,
    )
    batches_evaluated = (
        min(len(loader), args.max_batches) if args.max_batches else len(loader)
    )
    result = {
        "event": "reconstruction_evaluation",
        "checkpoint": str(args.checkpoint),
        "global_step": int(checkpoint.get("global_step", -1)),
        "split": args.split,
        "batches_evaluated": batches_evaluated,
        "device": str(device),
        "amp_bf16": amp_enabled,
        "metrics": metrics,
    }
    serialized = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
