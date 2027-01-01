#!/usr/bin/env python3
"""Evaluate a trained Haar-wavelet Stage-2 checkpoint on a prepared split."""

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
from cdlm.ncm_tokenizer.wavelet import WaveletQuantizedAutoencoder
from scripts.train_ncm_tokenizer import TokenChunkDataset, choose_device
from scripts.train_wavelet_stage2 import evaluate, evaluate_gaussian_output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ncm-wikipedia-ru-128"))
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=0, help="0 evaluates the full split.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    checkpoint_path = args.checkpoint.expanduser()
    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")
    if args.batch_size <= 0 or args.num_workers < 0 or args.max_batches < 0:
        raise SystemExit("batch-size must be positive; worker/batch limits non-negative.")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("stage") != "wavelet_quantized":
        raise SystemExit("Expected a wavelet_quantized Stage-2 checkpoint.")
    if not all(key in checkpoint for key in ("config", "model", "wavelet")):
        raise SystemExit("Wavelet checkpoint is missing config, model, or wavelet metadata.")
    global_step = int(checkpoint.get("global_step", 0))
    gaussian_weight = float(checkpoint.get("gaussian_final_weight", 0.0))
    wavelet_config = checkpoint["wavelet"]

    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise SystemExit(f"Missing dataset metadata: {metadata_path}")
    data_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    saved_metadata = checkpoint.get("data_metadata")
    if saved_metadata is not None and saved_metadata != data_metadata:
        raise SystemExit("Checkpoint dataset metadata differs from the selected dataset.")
    config = NCMTokenizerConfig.from_dict(checkpoint["config"])
    sequence_length = int(data_metadata["sequence_length"])
    if sequence_length != config.context_length:
        raise SystemExit("Dataset sequence length differs from checkpoint context length.")
    if int(data_metadata["vocab_size"]) != config.vocab_size:
        raise SystemExit("Dataset vocabulary size differs from checkpoint.")
    pad_id = int(data_metadata["token_ids"]["[PAD]"])
    if pad_id != config.pad_token_id:
        raise SystemExit("Dataset PAD token differs from checkpoint.")

    model = WaveletQuantizedAutoencoder(
        config,
        wavelet_levels=int(wavelet_config["levels"]),
        codebook_size=int(wavelet_config["codebook_size_per_band"]),
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint

    device = choose_device(args.device)
    amp_enabled = args.amp == "bf16" and device.type == "cuda"
    if amp_enabled and not torch.cuda.is_bf16_supported():
        raise SystemExit("BF16 was requested, but this CUDA device does not support BF16.")
    model.to(device).eval()

    split_path = args.data_dir / f"{args.split}.bin"
    dataset = TokenChunkDataset(split_path, sequence_length)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    metrics = evaluate(
        model, loader, device, pad_id, amp_enabled, args.max_batches
    )
    if gaussian_weight > 0:
        metrics.update(
            evaluate_gaussian_output(
                model, loader, device, amp_enabled, args.max_batches
            )
        )
    result = {
        "checkpoint": str(checkpoint_path),
        "global_step": global_step,
        "split": args.split,
        "max_batches": int(args.max_batches),
        "metrics": metrics,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output is not None:
        output = args.output.expanduser()
        if output.exists():
            raise SystemExit(f"Refusing to overwrite existing evaluation file: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
