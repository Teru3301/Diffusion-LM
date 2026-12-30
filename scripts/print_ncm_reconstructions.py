#!/usr/bin/env python3
"""Print five original/LEVEL-12 reconstruction pairs for all saved NCM variants."""

from __future__ import annotations

import argparse
import random
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
from tokenizers import Tokenizer as HFTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdlm.ncm_tokenizer import NCMTokenizer, NCMTokenizerConfig
from scripts.train_ncm_tokenizer import TokenChunkDataset, choose_device


def choose_run_dir(
    runs_dir: Path,
    *,
    label: str,
    include_any: tuple[str, ...],
    exclude_any: tuple[str, ...] = (),
    require_best: bool = True,
    prefer_scratch: bool = True,
) -> Path:
    """Find one run directory by its name; fail rather than guess."""
    candidates = []
    for latest in runs_dir.rglob("checkpoints/latest.pt"):
        run_dir = latest.parent.parent
        name = str(run_dir).lower()
        if not any(token in name for token in include_any):
            continue
        if any(token in name for token in exclude_any):
            continue
        if require_best and not (latest.parent / "best.pt").is_file():
            continue
        candidates.append(run_dir)

    scratch_candidates = [
        path for path in candidates if "scratch" in str(path).lower()
    ]
    if prefer_scratch and scratch_candidates:
        candidates = scratch_candidates

    if len(candidates) != 1:
        listed = "\n".join(f"  - {path}" for path in sorted(candidates))
        if not listed:
            listed = "  (no matching run directories found)"
        raise SystemExit(
            f"Cannot identify {label} unambiguously under {runs_dir}.\n"
            f"Matching candidates:\n{listed}\n"
            "Rename the run folder to include its variant name, or edit the "
            "discovery rules in this script."
        )
    return candidates[0]


def parse_indices(value: str) -> list[int]:
    try:
        indices = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Use comma-separated validation row indices"
        ) from exc
    if not indices or len(set(indices)) != len(indices) or min(indices) < 0:
        raise argparse.ArgumentTypeError(
            "Indices must be unique non-negative integers"
        )
    return indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/ncm-wikipedia-ru")
    )
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--indices", type=parse_indices, default=None)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be positive")
    return args


def main() -> int:
    args = parse_args()

    metadata_path = args.data_dir / "metadata.json"
    tokenizer_path = args.data_dir / "tokenizer.json"
    validation_path = args.data_dir / "validation.bin"
    for path in (metadata_path, tokenizer_path, validation_path):
        if not path.is_file():
            raise SystemExit(f"Required data file not found: {path}")

    # The legacy checkpoint path is documented explicitly in the experiment
    # context. The two scratch run folders are discovered by their names.
    legacy_run = args.runs_dir / "ncm-russian-tokenizer-legacy-control-100k"
    if not (legacy_run / "checkpoints/latest.pt").is_file():
        legacy_run = choose_run_dir(
            args.runs_dir,
            label="Legacy control 100k",
            include_any=("legacy", "control"),
            require_best=False,
            prefer_scratch=False,
        )

    uniform_run = choose_run_dir(
        args.runs_dir,
        label="Uniform scratch",
        include_any=("uniform",),
        exclude_any=("balanced-prefix", "continuation", "legacy-uniform-mix"),
    )
    mixed_run = choose_run_dir(
        args.runs_dir,
        label="Mixed scratch",
        include_any=("mixed", "mix"),
        exclude_any=("legacy-uniform-mix20-100k", "continuation"),
    )

    checkpoints = [
        ("Legacy control 100k", legacy_run / "checkpoints/latest.pt",
         "legacy_nested_dropout"),
        ("Uniform scratch best", uniform_run / "checkpoints/best.pt", "uniform"),
        ("Uniform scratch latest", uniform_run / "checkpoints/latest.pt", "uniform"),
        ("Mixed scratch best", mixed_run / "checkpoints/best.pt", "legacy_uniform_mix"),
        ("Mixed scratch latest", mixed_run / "checkpoints/latest.pt", "legacy_uniform_mix"),
    ]

    for label, path, _ in checkpoints:
        if not path.is_file():
            raise SystemExit(f"Checkpoint not found for {label}: {path}")

    metadata = __import__("json").loads(metadata_path.read_text(encoding="utf-8"))
    pad_id = int(metadata["token_ids"]["[PAD]"])
    context_length = int(metadata["sequence_length"])
    vocab_size = int(metadata["vocab_size"])

    tokenizer = HFTokenizer.from_file(str(tokenizer_path))
    dataset = TokenChunkDataset(validation_path, context_length)

    indices = args.indices
    if indices is None:
        if args.count > len(dataset):
            raise SystemExit(
                f"Requested {args.count} examples, but validation has {len(dataset)} rows"
            )
        indices = sorted(random.Random(args.seed).sample(range(len(dataset)), args.count))
    if max(indices) >= len(dataset):
        raise SystemExit(
            f"Validation has {len(dataset)} rows; requested index {max(indices)}"
        )

    device = choose_device(args.device)
    input_ids = torch.stack([dataset[index] for index in indices]).to(device)
    attention_mask = input_ids.ne(pad_id)
    originals = [
        tokenizer.decode(
            input_ids[row][attention_mask[row]].tolist(),
            skip_special_tokens=True,
        )
        for row in range(len(indices))
    ]

    amp_enabled = (
        args.amp == "bf16"
        and device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    with torch.inference_mode():
        for label, checkpoint_path, expected_strategy in checkpoints:
            checkpoint = torch.load(
                checkpoint_path, map_location=device, weights_only=True
            )
            config = NCMTokenizerConfig.from_dict(checkpoint["config"])

            if config.context_length != context_length:
                raise SystemExit(f"{label}: context length does not match dataset")
            if config.vocab_size != vocab_size:
                raise SystemExit(f"{label}: vocabulary size does not match dataset")
            if config.pad_token_id != pad_id:
                raise SystemExit(f"{label}: PAD token ID does not match dataset")
            if len(config.levels) < 12:
                raise SystemExit(f"{label}: checkpoint has fewer than 12 levels")

            actual_strategy = checkpoint.get(
                "prefix_sampling_strategy", "legacy_nested_dropout"
            )
            if actual_strategy != expected_strategy:
                raise SystemExit(
                    f"{label}: expected strategy {expected_strategy!r}, "
                    f"checkpoint contains {actual_strategy!r}"
                )

            model = NCMTokenizer(config).to(device)
            model.load_state_dict(checkpoint["model"])
            model.eval()

            amp_context = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if amp_enabled else nullcontext()
            )
            with amp_context:
                codes = model.encode(input_ids, attention_mask)
                logits = model.decode(
                    codes, num_levels=12, attention_mask=attention_mask
                )

            predicted_ids = logits.argmax(dim=-1)

            print(f"\n========== {label} ==========")
            for row, dataset_index in enumerate(indices):
                reconstructed = tokenizer.decode(
                    predicted_ids[row][attention_mask[row]].tolist(),
                    skip_special_tokens=True,
                )
                print(f"\n[Validation row {dataset_index}]")
                print("ИСХОДНЫЙ ТЕКСТ:")
                print(originals[row])
                print("\nВОССТАНОВЛЕННЫЙ ТЕКСТ:")
                print(reconstructed)

            del model, checkpoint, codes, logits, predicted_ids
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
