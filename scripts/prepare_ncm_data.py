#!/usr/bin/env python3
"""Prepare a reproducible Russian Wikipedia token corpus for the NCM tokenizer."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdlm.encoder.data import (
    BOS_TOKEN,
    DATASET_CONFIG,
    DATASET_NAME,
    DATASET_REVISION,
    EOS_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
    iter_article_texts,
    load_wikipedia_stream,
    train_bpe_tokenizer,
    write_token_chunks,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/ncm-wikipedia-ru"))
    parser.add_argument("--max-articles", type=int, default=20_000)
    parser.add_argument("--tokenizer-articles", type=int, default=20_000)
    parser.add_argument("--vocab-size", type=int, default=16_000)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--validation-percent", type=int, default=5)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument(
        "--tokenizer-path", type=Path, default=None,
        help="Reuse an existing Hugging Face tokenizers JSON instead of training a new BPE.",
    )
    parser.add_argument(
        "--tokenizer-metadata", type=Path, default=None,
        help="Metadata for --tokenizer-path; defaults to metadata.json beside the tokenizer.",
    )
    parser.add_argument("--revision", default=DATASET_REVISION)
    parser.add_argument("--shuffle-seed", type=int, default=42)
    parser.add_argument("--shuffle-buffer-size", type=int, default=10_000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.max_articles <= 0:
        parser.error("--max-articles must be positive")
    if args.tokenizer_path is None and args.tokenizer_articles <= 0:
        parser.error("--tokenizer-articles must be positive when training a new BPE")
    if args.tokenizer_metadata is not None and args.tokenizer_path is None:
        parser.error("--tokenizer-metadata requires --tokenizer-path")
    if args.sequence_length < 2:
        parser.error("--sequence-length must be at least 2")
    if args.vocab_size <= 260:
        parser.error("--vocab-size must exceed 260")
    if not 1 <= args.validation_percent <= 49:
        parser.error("--validation-percent must be between 1 and 49")
    if args.shuffle_buffer_size <= 0:
        parser.error("--shuffle-buffer-size must be positive")
    return args


def validate_reused_tokenizer_metadata(source_metadata: dict, args) -> None:
    """Reject tokenizer reuse when corpus/split provenance differs from this build."""
    expected = {
        "dataset_name": DATASET_NAME,
        "dataset_config": DATASET_CONFIG,
        "dataset_revision": args.revision,
        "vocab_size": args.vocab_size,
        "source_split": "train",
        "source_language": "ru",
        "validation_percent": args.validation_percent,
        "shuffle_seed": args.shuffle_seed,
        "shuffle_buffer_size": args.shuffle_buffer_size,
        "max_articles": args.max_articles,
    }
    mismatches = [
        f"{key}: source={source_metadata.get(key)!r}, requested={value!r}"
        for key, value in expected.items()
        if source_metadata.get(key) != value
    ]
    if mismatches:
        raise ValueError(
            "Existing tokenizer metadata is not compatible with this dataset build: "
            + "; ".join(mismatches)
        )


def load_reused_tokenizer(args):
    """Load an existing BPE and verify it against the source dataset metadata."""
    source_path = args.tokenizer_path
    if source_path is None or not source_path.is_file():
        raise FileNotFoundError(f"Existing tokenizer not found: {source_path}")

    metadata_path = args.tokenizer_metadata or (source_path.parent / "metadata.json")
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Tokenizer source metadata not found: {metadata_path}. "
            "Pass --tokenizer-metadata explicitly."
        )
    source_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    validate_reused_tokenizer_metadata(source_metadata, args)

    try:
        from tokenizers import Tokenizer
    except ImportError as exc:  # pragma: no cover - depends on optional env setup
        raise RuntimeError(
            "The compatible Hugging Face 'tokenizers' package is required."
        ) from exc

    tokenizer = Tokenizer.from_file(str(source_path))
    actual_vocab_size = tokenizer.get_vocab_size()
    if actual_vocab_size != args.vocab_size:
        raise ValueError(
            f"Existing tokenizer vocabulary is {actual_vocab_size}, "
            f"but --vocab-size requests {args.vocab_size}."
        )

    token_ids = {
        PAD_TOKEN: tokenizer.token_to_id(PAD_TOKEN),
        UNK_TOKEN: tokenizer.token_to_id(UNK_TOKEN),
        BOS_TOKEN: tokenizer.token_to_id(BOS_TOKEN),
        EOS_TOKEN: tokenizer.token_to_id(EOS_TOKEN),
    }
    if any(value is None for value in token_ids.values()):
        raise ValueError("Existing tokenizer must contain PAD, UNK, BOS, and EOS tokens")
    if token_ids != source_metadata.get("token_ids"):
        raise ValueError(
            "Existing tokenizer special-token IDs do not match its source metadata."
        )
    return tokenizer, source_metadata, metadata_path


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.json"
    target_tokenizer_path = output_dir / "tokenizer.json"

    if metadata_path.exists() and not args.overwrite:
        raise SystemExit(
            f"{metadata_path} already exists. Use --overwrite to rebuild the corpus."
        )
    if (
        args.overwrite
        and args.tokenizer_path is not None
        and args.tokenizer_path.resolve() == target_tokenizer_path.resolve()
    ):
        raise SystemExit(
            "--overwrite cannot delete the same tokenizer file used as --tokenizer-path."
        )
    if args.tokenizer_path is not None:
        tokenizer, tokenizer_source_metadata, tokenizer_metadata_path = (
            load_reused_tokenizer(args)
        )
        print(
            f"Reusing BPE tokenizer {args.tokenizer_path} "
            f"(vocabulary {tokenizer.get_vocab_size():,}); "
            "no tokenizer retraining will be performed."
        )
    else:
        tokenizer_source_metadata = None
        tokenizer_metadata_path = None
        print(
            f"Training byte-level BPE on up to {args.tokenizer_articles:,} "
            "Russian Wikipedia articles..."
        )
        tokenizer_stream = load_wikipedia_stream(
            args.revision,
            shuffle_seed=args.shuffle_seed,
            shuffle_buffer_size=args.shuffle_buffer_size,
        )
        tokenizer = train_bpe_tokenizer(
            iter_article_texts(tokenizer_stream, args.tokenizer_articles),
            vocab_size=args.vocab_size,
            min_frequency=args.min_frequency,
        )

    if args.overwrite:
        for name in ("train.bin", "validation.bin", "tokenizer.json", "metadata.json"):
            path = output_dir / name
            if path.exists():
                path.unlink()

    if args.tokenizer_path is not None:
        if args.tokenizer_path.resolve() != target_tokenizer_path.resolve():
            shutil.copyfile(args.tokenizer_path, target_tokenizer_path)
    else:
        tokenizer.save(str(target_tokenizer_path))

    token_ids = {
        PAD_TOKEN: tokenizer.token_to_id(PAD_TOKEN),
        UNK_TOKEN: tokenizer.token_to_id(UNK_TOKEN),
        BOS_TOKEN: tokenizer.token_to_id(BOS_TOKEN),
        EOS_TOKEN: tokenizer.token_to_id(EOS_TOKEN),
    }
    print(f"BPE vocabulary: {tokenizer.get_vocab_size():,}")
    print(
        f"Tokenizing up to {args.max_articles:,} articles into "
        f"{args.sequence_length}-token chunks..."
    )
    data_stream = load_wikipedia_stream(
        args.revision,
        shuffle_seed=args.shuffle_seed,
        shuffle_buffer_size=args.shuffle_buffer_size,
    )
    counts = write_token_chunks(
        data_stream,
        tokenizer,
        output_dir,
        sequence_length=args.sequence_length,
        validation_percent=args.validation_percent,
        max_articles=args.max_articles,
    )
    metadata = {
        "dataset_name": DATASET_NAME,
        "dataset_config": DATASET_CONFIG,
        "dataset_revision": args.revision,
        "source_split": "train",
        "source_language": "ru",
        "sequence_length": args.sequence_length,
        "vocab_size": tokenizer.get_vocab_size(),
        "token_ids": token_ids,
        "tokenizer_reused": args.tokenizer_path is not None,
        "tokenizer_source": (
            str(args.tokenizer_path) if args.tokenizer_path is not None else None
        ),
        "tokenizer_source_metadata": (
            str(tokenizer_metadata_path) if tokenizer_metadata_path is not None else None
        ),
        "tokenizer_training_articles": (
            tokenizer_source_metadata.get("tokenizer_training_articles")
            if tokenizer_source_metadata is not None
            else args.tokenizer_articles
        ),
        "validation_percent": args.validation_percent,
        "shuffle_seed": args.shuffle_seed,
        "shuffle_buffer_size": args.shuffle_buffer_size,
        "max_articles": args.max_articles,
        **counts,
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("\nPrepared NCM data:")
    print(f"  train chunks:      {counts['train_chunks']:,}")
    print(f"  validation chunks: {counts['validation_chunks']:,}")
    print(f"  vocabulary:        {metadata['vocab_size']:,}")
    print(f"  output:            {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
