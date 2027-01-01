#!/usr/bin/env python3
"""Run validation/test evaluation on a Fourier product-quantized checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cdlm.ncm_tokenizer.config import NCMTokenizerConfig
from cdlm.ncm_tokenizer.fourier import FOURIER_MODES, FourierTokenizer
from scripts.train_fourier_tokenizer import evaluate
from scripts.train_ncm_tokenizer import TokenChunkDataset, choose_device


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ncm-wikipedia-ru-128"))
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=0, help="0 evaluates the full split")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or args.num_workers < 0 or args.max_batches < 0:
        parser.error("invalid batch/worker limit")
    if not args.checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")
    metadata = json.loads((args.data_dir / "metadata.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("stage") != "fourier_quantized":
        raise SystemExit("expected a Fourier tokenizer checkpoint")
    mode = checkpoint.get("mode")
    if mode not in FOURIER_MODES:
        raise SystemExit(f"unsupported Fourier mode: {mode!r}")
    if checkpoint.get("data_metadata") not in (None, metadata):
        raise SystemExit("checkpoint dataset metadata differs")
    config = NCMTokenizerConfig.from_dict(checkpoint["config"])
    if int(metadata["sequence_length"]) != config.context_length:
        raise SystemExit("dataset sequence length differs from checkpoint")
    if int(metadata["vocab_size"]) != config.vocab_size:
        raise SystemExit("dataset vocabulary differs from checkpoint")
    if int(metadata["token_ids"]["[PAD]"]) != config.pad_token_id:
        raise SystemExit("dataset PAD ID differs from checkpoint")
    q = checkpoint["quantizer"]
    model = FourierTokenizer(
        config, mode=mode, num_subspaces=int(q["num_subspaces"]),
        codebook_size=int(q["codebook_size"]), ema_decay=float(q["ema_decay"]),
        ema_epsilon=float(q["ema_epsilon"]), restart_threshold=float(q["restart_threshold"]),
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    step = int(checkpoint.get("global_step", -1))
    del checkpoint
    device = choose_device(args.device)
    amp_enabled = args.amp == "bf16" and device.type == "cuda"
    if amp_enabled and not torch.cuda.is_bf16_supported():
        raise SystemExit("BF16 was requested but the GPU does not support it")
    model.to(device).eval()
    dataset = TokenChunkDataset(args.data_dir / f"{args.split}.bin", config.context_length)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, drop_last=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    metrics = evaluate(
        model, loader, device=device, pad_token_id=config.pad_token_id,
        amp_enabled=amp_enabled, max_batches=args.max_batches,
    )
    result = {
        "event": "fourier_reconstruction_evaluation",
        "checkpoint": str(args.checkpoint), "global_step": step, "mode": mode,
        "split": args.split,
        "batches_evaluated": min(len(loader), args.max_batches) if args.max_batches else len(loader),
        "device": str(device), "amp_bf16": amp_enabled, "metrics": metrics,
    }
    serialized = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output is not None:
        if args.output.exists():
            raise SystemExit(f"refusing to overwrite: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
