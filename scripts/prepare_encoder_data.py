#!/usr/bin/env python3
"""Prepare a small, reproducible Russian Wikipedia corpus for encoder training."""

from __future__ import annotations

import argparse
import json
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
    parser.add_argument("--output-dir", type=Path, default=Path("data/encoder-wikipedia-ru"))
    parser.add_argument("--max-articles", type=int, default=20_000)
    parser.add_argument("--tokenizer-articles", type=int, default=20_000)
    parser.add_argument("--vocab-size", type=int, default=32_000)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--validation-percent", type=int, default=5)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--revision", default=DATASET_REVISION)
    parser.add_argument("--shuffle-seed", type=int, default=42)
    parser.add_argument("--shuffle-buffer-size", type=int, default=10_000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.max_articles <= 0 or args.tokenizer_articles <= 0:
        parser.error("--max-articles and --tokenizer-articles must be positive")
    if args.sequence_length <= 0:
        parser.error("--sequence-length must be positive")
    if not 1 <= args.validation_percent <= 49:
        parser.error("--validation-percent must be between 1 and 49")
    if args.vocab_size <= 260:
        parser.error("--vocab-size must exceed 260")
    if args.shuffle_buffer_size <= 0:
        parser.error("--shuffle-buffer-size must be positive")
    return args


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.json"

    if metadata_path.exists() and not args.overwrite:
        raise SystemExit(
            f"{metadata_path} already exists. Pass --overwrite to rebuild the prepared dataset."
        )
    if args.overwrite:
        for filename in ("train.bin", "validation.bin", "tokenizer.json", "metadata.json"):
            path = output_dir / filename
            if path.exists():
                path.unlink()

    print(
        f"Training byte-level BPE on up to {args.tokenizer_articles:,} Russian Wikipedia articles..."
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
    tokenizer.save(str(output_dir / "tokenizer.json"))

    token_ids = {
        PAD_TOKEN: tokenizer.token_to_id(PAD_TOKEN),
        UNK_TOKEN: tokenizer.token_to_id(UNK_TOKEN),
        BOS_TOKEN: tokenizer.token_to_id(BOS_TOKEN),
        EOS_TOKEN: tokenizer.token_to_id(EOS_TOKEN),
    }
    print(f"Tokenizer vocabulary: {tokenizer.get_vocab_size():,} tokens")
    print(f"Preparing at most {args.max_articles:,} articles into fixed-length chunks...")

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
        "source_license": "CC-BY-SA-3.0 and GFDL (Wikimedia Wikipedia dataset card)",
        "sequence_length": args.sequence_length,
        "vocab_size": tokenizer.get_vocab_size(),
        "token_ids": token_ids,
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

    print("\nDataset preparation complete:")
    print(f"  output: {output_dir}")
    print(f"  articles seen: {counts['articles_seen']:,}")
    print(f"  train chunks: {counts['train_chunks']:,}")
    print(f"  validation chunks: {counts['validation_chunks']:,}")
    print(f"  vocabulary: {metadata['vocab_size']:,}")
    print(f"  metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
