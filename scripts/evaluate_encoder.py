#!/usr/bin/env python3
"""Print validation text reconstructions from every trained encoder prefix."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdlm.encoder import EncoderConfig, ResidualNCMEncoder, diagnostic_reconstruction_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/encoder-wikipedia-ru/checkpoints/best.pt"),
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/encoder-wikipedia-ru"))
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--num-examples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-chars", type=int, default=1200)
    args = parser.parse_args()
    if args.num_examples <= 0:
        parser.error("--num-examples must be positive")
    if args.max_chars < 0:
        parser.error("--max-chars must be non-negative")
    return args


def shorten(text: str, max_chars: int) -> str:
    if max_chars == 0 or len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + " …"


def main() -> int:
    args = parse_args()
    metadata_path = args.data_dir / "metadata.json"
    tokenizer_path = args.data_dir / "tokenizer.json"
    if not metadata_path.is_file() or not tokenizer_path.is_file():
        raise SystemExit(f"Missing prepared data metadata or tokenizer in {args.data_dir}")
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise SystemExit("Install project requirements to use the tokenizer.") from exc

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = EncoderConfig(**checkpoint["config"])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise SystemExit("Tokenizer vocabulary size does not match checkpoint configuration")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested, but CUDA is unavailable")
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    row_count = int(metadata[f"{args.split}_chunks"])
    sequence_length = int(metadata["sequence_length"])
    pad_id = int(metadata["token_ids"]["[PAD]"])
    bin_path = args.data_dir / f"{args.split}.bin"
    expected_bytes = row_count * sequence_length * np.dtype(np.int32).itemsize
    if bin_path.stat().st_size != expected_bytes:
        raise SystemExit(f"{bin_path} size does not match metadata.json")

    rows = np.memmap(
        bin_path,
        mode="r",
        dtype=np.int32,
        shape=(row_count, sequence_length),
    )
    rng = np.random.default_rng(args.seed)
    indices = rng.choice(row_count, size=min(args.num_examples, row_count), replace=False)

    model = ResidualNCMEncoder(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    print(
        f"checkpoint step={checkpoint['global_step']} | split={args.split} | "
        f"device={device} | latent_counts={config.latent_counts}"
    )

    with torch.inference_mode():
        for example_number, row_index in enumerate(indices, start=1):
            values = np.asarray(rows[int(row_index)], dtype=np.int64).copy()
            input_ids = torch.from_numpy(values).unsqueeze(0).to(device)
            attention_mask = input_ids.ne(pad_id)
            output = model(input_ids, attention_mask)
            losses = diagnostic_reconstruction_loss(output, input_ids, attention_mask)

            valid_ids = input_ids[0][attention_mask[0]].tolist()
            original_text = tokenizer.decode(valid_ids, skip_special_tokens=True)
            print(f"\n{'=' * 18} example {example_number} (row {int(row_index)}) {'=' * 18}")
            print("ORIGINAL:")
            print(shorten(original_text, args.max_chars))

            for level_index, logits in enumerate(output.diagnostic_logits, start=1):
                predicted_ids = logits.argmax(dim=-1)[0][attention_mask[0]].tolist()
                reconstructed = tokenizer.decode(predicted_ids, skip_special_tokens=True)
                correct = sum(
                    int(predicted == target)
                    for predicted, target in zip(predicted_ids, valid_ids)
                )
                accuracy = correct / max(1, len(valid_ids))
                print(
                    f"\nLEVEL {level_index} | "
                    f"CE={losses.per_level[level_index - 1].item():.4f} | "
                    f"token_acc={accuracy:.4f}"
                )
                print(shorten(reconstructed, args.max_chars))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
