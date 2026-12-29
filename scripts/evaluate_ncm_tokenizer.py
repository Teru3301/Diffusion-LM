#!/usr/bin/env python3
"""Inspect multiscale NCM reconstructions on the Russian validation corpus."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tokenizers import Tokenizer as HFTokenizer

from cdlm.ncm_tokenizer import NCMTokenizer, NCMTokenizerConfig
class TokenChunkDataset(torch.utils.data.Dataset):
    def __init__(self, path: Path, sequence_length: int) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        row_bytes = sequence_length * np.dtype(np.int32).itemsize
        file_size = path.stat().st_size
        if file_size == 0 or file_size % row_bytes:
            raise RuntimeError(f"Invalid fixed-length token data: {path}")
        self.data = np.memmap(path, mode="r", dtype=np.int32,
                              shape=(file_size // row_bytes, sequence_length))

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.from_numpy(self.data[index].copy()).long()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/ncm-russian-tokenizer/checkpoints/best.pt"),
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/ncm-wikipedia-ru"))
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--num-examples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.num_examples <= 0:
        raise SystemExit("--num-examples must be positive")
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = NCMTokenizerConfig.from_dict(checkpoint["config"])
    model = NCMTokenizer(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    hf_tokenizer = HFTokenizer.from_file(str(args.data_dir / "tokenizer.json"))
    metadata = json.loads((args.data_dir / "metadata.json").read_text(encoding="utf-8"))
    pad_id = int(metadata["token_ids"]["[PAD]"])
    dataset = TokenChunkDataset(
        args.data_dir / f"{args.split}.bin", config.context_length
    )

    generator = torch.Generator().manual_seed(args.seed)
    count = min(args.num_examples, len(dataset))
    selected = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    print(f"checkpoint step: {checkpoint.get('global_step', 'unknown')}")
    print(f"device: {device}; split: {args.split}; examples: {count}")
    print(f"levels: {config.levels}")
    print("=" * 88)

    for example_index, row in enumerate(selected, 1):
        ids = dataset[row].unsqueeze(0).to(device)
        mask = ids.ne(pad_id)
        with torch.inference_mode():
            output = model(ids, mask)
            all_prefix_logits = model.decode_multiscales(output.indices, mask)

        target_ids = ids[0][mask[0]].tolist()
        print(f"\nEXAMPLE {example_index} (dataset row {row})")
        print("ORIGINAL:")
        print(hf_tokenizer.decode(target_ids, skip_special_tokens=True))

        for level_index, logits in enumerate(all_prefix_logits, 1):
            predictions = logits.argmax(dim=-1)[0][mask[0]].tolist()
            ce = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                ids.reshape(-1),
                ignore_index=pad_id,
            ).item()
            accuracy = sum(
                int(pred == target)
                for pred, target in zip(predictions, target_ids)
            ) / max(1, len(target_ids))
            print(f"\nLEVEL {level_index}/{config.num_levels} "
                  f"(codes={config.levels[level_index - 1]}, "
                  f"CE={ce:.4f}, token_acc={accuracy:.4f})")
            print(hf_tokenizer.decode(predictions, skip_special_tokens=True))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
