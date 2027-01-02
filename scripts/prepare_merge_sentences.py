#!/usr/bin/env python3
"""Prepare sentence-level train/validation data for CDLM Merge Stage A."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cdlm.encoder.data import DATASET_CONFIG, DATASET_NAME, DATASET_REVISION, is_validation_article, load_wikipedia_stream
from cdlm.merge.data import split_sentences


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SplitWriter:
    def __init__(self, root: Path, split: str):
        self.bin_tmp = root / f"{split}.bin.tmp"
        self.idx_tmp = root / f"{split}.idx.tmp"
        self.grp_tmp = root / f"{split}.grp.tmp"
        self.bin_handle = self.bin_tmp.open("wb")
        self.idx_rows: list[tuple[int, int]] = []
        self.group_ids: list[int] = []
        self.token_offset = 0

    def add(self, token_ids: list[int], group_id: int) -> None:
        if not token_ids:
            return
        values = np.asarray(token_ids, dtype=np.int32)
        values.tofile(self.bin_handle)
        self.idx_rows.append((self.token_offset, len(token_ids)))
        self.group_ids.append(int(group_id))
        self.token_offset += len(token_ids)

    def close(self, root: Path, split: str) -> int:
        self.bin_handle.close()
        index = np.asarray(self.idx_rows, dtype=np.int64).reshape(-1, 2)
        with self.idx_tmp.open("wb") as handle:
            index.tofile(handle)
        groups = np.asarray(self.group_ids, dtype=np.int64)
        with self.grp_tmp.open("wb") as handle:
            groups.tofile(handle)
        self.bin_tmp.replace(root / f"{split}.bin")
        self.idx_tmp.replace(root / f"{split}.idx")
        self.grp_tmp.replace(root / f"{split}.grp")
        return len(self.idx_rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data-dir", type=Path, default=Path("data/ncm-wikipedia-ru-128"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/merge-sentences-128"))
    parser.add_argument("--max-articles", type=int, default=0, help="0 uses max_articles from source metadata")
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--min-content-tokens", type=int, default=2)
    parser.add_argument("--validation-percent", type=int, default=0, help="0 reuses source metadata")
    parser.add_argument("--shuffle-seed", type=int, default=-1, help="-1 reuses source metadata")
    parser.add_argument("--shuffle-buffer-size", type=int, default=0, help="0 reuses source metadata")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.max_articles < 0 or args.context_length < 4 or args.min_content_tokens < 1:
        parser.error("invalid article, context, or minimum sentence length")
    if args.validation_percent not in range(0, 50):
        parser.error("--validation-percent must be 0 or between 1 and 49")
    if args.shuffle_seed < -1 or args.shuffle_buffer_size < 0:
        parser.error("invalid shuffle parameters")
    return args


def main() -> int:
    args = parse_args()
    source_dir = args.source_data_dir
    source_metadata_path = source_dir / "metadata.json"
    tokenizer_path = source_dir / "tokenizer.json"
    if not source_metadata_path.is_file() or not tokenizer_path.is_file():
        raise SystemExit(
            "source-data-dir must contain metadata.json and tokenizer.json from the Fourier dataset"
        )
    source_metadata = json.loads(source_metadata_path.read_text(encoding="utf-8"))
    revision = source_metadata.get("dataset_revision", DATASET_REVISION)
    max_articles = args.max_articles or int(source_metadata.get("max_articles", 20_000))
    validation_percent = args.validation_percent or int(source_metadata["validation_percent"])
    shuffle_seed = args.shuffle_seed if args.shuffle_seed >= 0 else int(source_metadata["shuffle_seed"])
    shuffle_buffer_size = args.shuffle_buffer_size or int(source_metadata["shuffle_buffer_size"])
    if source_metadata.get("dataset_name") != DATASET_NAME:
        raise SystemExit("source metadata dataset_name is not the expected Wikipedia corpus")
    if source_metadata.get("dataset_config") != DATASET_CONFIG:
        raise SystemExit("source metadata dataset_config is not the expected Russian corpus")
    if source_metadata.get("sequence_length") != args.context_length:
        raise SystemExit("source tokenizer context length differs from --context-length")
    if validation_percent != int(source_metadata["validation_percent"]):
        raise SystemExit("validation_percent must match the source article-level split")
    if shuffle_seed != int(source_metadata["shuffle_seed"]):
        raise SystemExit("shuffle_seed must match the source article ordering")
    if shuffle_buffer_size != int(source_metadata["shuffle_buffer_size"]):
        raise SystemExit("shuffle_buffer_size must match the source article ordering")
    if max_articles > int(source_metadata["max_articles"]):
        raise SystemExit("max_articles cannot exceed the article set used for the tokenizer")

    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise SystemExit("Install compatible tokenizers with: python -m pip install 'tokenizers>=0.23.1,<1.0'") from exc
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    special = {
        token: tokenizer.token_to_id(token)
        for token in ("[PAD]", "[BOS]", "[EOS]")
    }
    if any(value is None for value in special.values()):
        raise SystemExit("tokenizer must contain [PAD], [BOS], and [EOS]")
    if tokenizer.get_vocab_size() != int(source_metadata["vocab_size"]):
        raise SystemExit("tokenizer vocabulary differs from source metadata")
    if special != {
        "[PAD]": source_metadata["token_ids"]["[PAD]"],
        "[BOS]": source_metadata["token_ids"]["[BOS]"],
        "[EOS]": source_metadata["token_ids"]["[EOS]"],
    }:
        raise SystemExit("special token IDs differ from source metadata")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_files = [
        output_dir / name for name in
        ("train.bin", "train.idx", "train.grp", "validation.bin", "validation.idx", "validation.grp", "metadata.json")
    ]
    if any(path.exists() for path in expected_files) and not args.overwrite:
        raise SystemExit(f"{output_dir} already contains sentence data; use --overwrite to rebuild")
    if args.overwrite:
        for path in expected_files:
            if path.exists():
                path.unlink()
        for path in (
            output_dir / "train.bin.tmp", output_dir / "validation.bin.tmp",
            output_dir / "train.idx.tmp", output_dir / "validation.idx.tmp",
            output_dir / "train.grp.tmp", output_dir / "validation.grp.tmp",
        ):
            if path.exists():
                path.unlink()

    writers = {
        "train": SplitWriter(output_dir, "train"),
        "validation": SplitWriter(output_dir, "validation"),
    }
    stats = {
        "articles_seen": 0, "train_articles": 0, "validation_articles": 0,
        "train_sentences": 0, "validation_sentences": 0,
        "skipped_empty_sentences": 0, "skipped_too_long_sentences": 0,
    }
    pad_id = int(special["[PAD]"])
    bos_id = int(special["[BOS]"])
    eos_id = int(special["[EOS]"])
    stream = load_wikipedia_stream(
        revision, shuffle_seed=shuffle_seed, shuffle_buffer_size=shuffle_buffer_size
    )
    for record in stream:
        if stats["articles_seen"] >= max_articles:
            break
        stats["articles_seen"] += 1
        body = str(record.get("text") or "").strip()
        if not body:
            continue
        article_id = record.get("id") or record.get("url") or stats["articles_seen"]
        split = "validation" if is_validation_article(article_id, validation_percent) else "train"
        stats[f"{split}_articles"] += 1
        for sentence in split_sentences(body):
            encoded = tokenizer.encode(sentence, add_special_tokens=False).ids
            if len(encoded) < args.min_content_tokens:
                stats["skipped_empty_sentences"] += 1
                continue
            sequence = [bos_id, *encoded, eos_id]
            if len(sequence) > args.context_length:
                stats["skipped_too_long_sentences"] += 1
                continue
            writers[split].add(sequence, group_id=stats["articles_seen"])
            stats[f"{split}_sentences"] += 1

    train_count = writers["train"].close(output_dir, "train")
    validation_count = writers["validation"].close(output_dir, "validation")
    if train_count == 0 or validation_count == 0:
        raise SystemExit("sentence preparation produced an empty train or validation split")
    metadata = {
        "stage": "merge_sentence_data",
        "dataset_name": DATASET_NAME,
        "dataset_config": DATASET_CONFIG,
        "dataset_revision": revision,
        "context_length": args.context_length,
        "vocab_size": tokenizer.get_vocab_size(),
        "token_ids": source_metadata["token_ids"],
        "validation_percent": validation_percent,
        "shuffle_seed": shuffle_seed,
        "shuffle_buffer_size": shuffle_buffer_size,
        "max_articles": max_articles,
        "source_tokenizer_sha256": file_sha256(tokenizer_path),
        "source_metadata_sha256": file_sha256(source_metadata_path),
        "source_data_dir": str(source_dir),
        "sentence_splitter": "regex-boundary-punctuation-v1",
        "group_index": "per-sentence source article ordinal, int64 in train.grp/validation.grp",
        **stats,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"train sequences: {train_count:,}; validation sequences: {validation_count:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
