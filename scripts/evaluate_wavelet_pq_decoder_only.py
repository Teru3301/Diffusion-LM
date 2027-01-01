#!/usr/bin/env python3
"""Evaluate a trained Wavelet product-quantized decoder checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cdlm.ncm_tokenizer.config import NCMTokenizerConfig
from cdlm.ncm_tokenizer.wavelet_pq import WaveletProductQuantizedAutoencoder
from scripts.train_ncm_tokenizer import TokenChunkDataset, choose_device
from scripts.train_wavelet_pq_decoder_only import evaluate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ncm-wikipedia-ru-128"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="Validation batches; 0 evaluates the full validation split.",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or args.num_workers < 0 or args.max_batches < 0:
        parser.error("--batch-size must be positive; other counts must be non-negative")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.checkpoint = args.checkpoint.expanduser()
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
    if args.output.exists():
        raise SystemExit(
            f"Output already exists: {args.output}. Choose a fresh --output path."
        )

    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise SystemExit(f"Missing {metadata_path}; prepare the dataset first.")
    data_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True
    )
    if checkpoint.get("stage") != "wavelet_product_quantized_decoder_adaptation":
        raise SystemExit("Expected a Wavelet product-quantized decoder checkpoint.")
    if checkpoint.get("data_metadata") not in (None, data_metadata):
        raise SystemExit("Checkpoint dataset metadata differs from data-dir.")
    quantization = checkpoint.get("wavelet_product_quantization", {})
    if not quantization.get("decoder_only_training"):
        raise SystemExit("Checkpoint does not identify a decoder-only PQ experiment.")

    config = NCMTokenizerConfig.from_dict(checkpoint["config"])
    levels = int(quantization["levels"])
    subspaces = int(quantization["num_subspaces_per_band"])
    codebook_size = int(quantization["codebook_size_per_subspace"])
    if int(data_metadata["sequence_length"]) != config.context_length:
        raise SystemExit("Dataset sequence length differs from checkpoint config.")
    if int(data_metadata["vocab_size"]) != config.vocab_size:
        raise SystemExit("Dataset vocabulary size differs from checkpoint config.")
    if int(data_metadata["token_ids"]["[PAD]"]) != config.pad_token_id:
        raise SystemExit("Dataset PAD token differs from checkpoint config.")

    device = choose_device(args.device)
    amp_enabled = args.amp == "bf16" and device.type == "cuda"
    if amp_enabled and not torch.cuda.is_bf16_supported():
        raise SystemExit("BF16 was requested, but this CUDA device does not support BF16.")
    if args.amp == "bf16" and device.type != "cuda":
        print("BF16 autocast is CUDA-only; continuing without autocast.")

    model = WaveletProductQuantizedAutoencoder(
        config,
        wavelet_levels=levels,
        num_subspaces=subspaces,
        codebook_size=codebook_size,
        restart_threshold=0.0,
    ).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    model.eval()
    for band in model.band_quantizers:
        band.eval()

    dataset = TokenChunkDataset(
        args.data_dir / "validation.bin", config.context_length
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    metrics = evaluate(
        model,
        loader,
        device=device,
        amp_enabled=amp_enabled,
        max_batches=args.max_batches,
    )
    payload: dict[str, Any] = {
        "experiment": "wavelet_product_quantized_decoder_only",
        "checkpoint": str(args.checkpoint),
        "data_dir": str(args.data_dir),
        "split": "validation",
        "amp": "bf16" if amp_enabled else "none",
        "training": False,
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        f"continuous-latent control CE={metrics['continuous_latent_control']['ce']:.5f}; "
        f"bits/sequence={metrics['bits_per_sequence']}"
    )
    for item in metrics["prefixes"]:
        print(
            f"prefix {item['depth']}: CE={item['ce']:.5f}; "
            f"token_acc={item['token_accuracy']:.2%}; "
            f"sequence_acc={item['sequence_accuracy']:.2%}"
        )
    for item in metrics["bands"]:
        print(
            f"band {item['index']}: relative_rmse="
            f"{item['relative_quantization_rmse']:.4f}; "
            f"mean_subspace_perplexity={item['mean_subspace_perplexity']:.1f}; "
            f"mean_utilization={item['mean_subspace_utilization']:.1%}"
        )
    print(f"Saved metrics: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
