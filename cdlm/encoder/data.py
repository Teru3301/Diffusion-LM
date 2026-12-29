"""Dataset and tokenizer utilities for the encoder-only Stage 1 experiments."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

DATASET_NAME = "wikimedia/wikipedia"
DATASET_CONFIG = "20231101.ru"
DATASET_REVISION = "90f4255398cf28a623e5843079bd99bce484e8ba"

PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"
BOS_TOKEN = "[BOS]"
EOS_TOKEN = "[EOS]"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]


def article_text(record: Mapping[str, object]) -> str:
    """Return a compact title + body text for one Wikimedia article."""
    title = str(record.get("title") or "").strip()
    body = str(record.get("text") or "").strip()
    if not body:
        return ""
    return f"{title}\n\n{body}" if title else body


def is_validation_article(article_id: object, validation_percent: int = 5) -> bool:
    """Assign complete articles to a deterministic validation split."""
    if not 1 <= validation_percent <= 49:
        raise ValueError("validation_percent must be between 1 and 49")
    key = str(article_id).encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    bucket = int.from_bytes(digest, byteorder="big") % 100
    return bucket < validation_percent


def train_bpe_tokenizer(
    texts: Iterable[str],
    *,
    vocab_size: int = 32_000,
    min_frequency: int = 2,
):
    """Train a byte-level BPE tokenizer; tokenizers is imported only on use."""
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        from tokenizers.trainers import BpeTrainer
    except ImportError as exc:  # pragma: no cover - depends on optional env setup
        raise RuntimeError(
            "A compatible Hugging Face 'tokenizers' package is required. "
            "Install or upgrade it with: python -m pip install --upgrade tokenizers"
        ) from exc

    if vocab_size <= len(SPECIAL_TOKENS) + 256:
        raise ValueError("vocab_size must exceed the special-token and byte-alphabet minimum")

    tokenizer = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.pre_tokenizer = byte_level
    tokenizer.decoder = decoders.ByteLevel()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    for token in SPECIAL_TOKENS:
        if tokenizer.token_to_id(token) is None:
            raise RuntimeError(f"Tokenizer training did not create required token {token}")
    return tokenizer


def load_wikipedia_stream(
    revision: str = DATASET_REVISION,
    *,
    shuffle_seed: int = 42,
    shuffle_buffer_size: int = 10_000,
):
    """Open and deterministically shuffle the pinned Russian Wikipedia stream."""
    if shuffle_buffer_size <= 0:
        raise ValueError("shuffle_buffer_size must be positive")
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - depends on optional env setup
        raise RuntimeError(
            "The 'datasets' package is required. Install project requirements first."
        ) from exc

    dataset = load_dataset(
        DATASET_NAME,
        DATASET_CONFIG,
        split="train",
        streaming=True,
        revision=revision,
    )
    return dataset.shuffle(seed=shuffle_seed, buffer_size=shuffle_buffer_size)


def iter_article_texts(records: Iterable[Mapping[str, object]], limit: int) -> Iterator[str]:
    """Yield at most limit non-empty article texts."""
    count = 0
    for record in records:
        text = article_text(record)
        if not text:
            continue
        yield text
        count += 1
        if count >= limit:
            break


def write_token_chunks(
    records: Iterable[Mapping[str, object]],
    tokenizer,
    output_dir: str | Path,
    *,
    sequence_length: int = 256,
    validation_percent: int = 5,
    max_articles: int = 20_000,
) -> dict[str, int]:
    """Tokenize articles and write fixed-length int32 chunks to train/validation bins.

    Splitting happens at article level, before chunking, so chunks from one
    article cannot leak between training and validation.
    """
    import numpy as np

    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if max_articles <= 0:
        raise ValueError("max_articles must be positive")
    if not 1 <= validation_percent <= 49:
        raise ValueError("validation_percent must be between 1 and 49")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    pad_id = tokenizer.token_to_id(PAD_TOKEN)
    bos_id = tokenizer.token_to_id(BOS_TOKEN)
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    if pad_id is None or bos_id is None or eos_id is None:
        raise ValueError("tokenizer must contain PAD, BOS, and EOS tokens")

    counts = {
        "articles_seen": 0,
        "train_articles": 0,
        "validation_articles": 0,
        "train_chunks": 0,
        "validation_chunks": 0,
    }

    with (output_path / "train.bin").open("wb") as train_file, (
        output_path / "validation.bin"
    ).open("wb") as validation_file:
        for record in records:
            if counts["articles_seen"] >= max_articles:
                break
            counts["articles_seen"] += 1

            text = article_text(record)
            if not text:
                continue

            article_id = record.get("id") or record.get("url") or counts["articles_seen"]
            is_validation = is_validation_article(article_id, validation_percent)
            target_file = validation_file if is_validation else train_file
            article_key = "validation" if is_validation else "train"
            counts[f"{article_key}_articles"] += 1

            token_ids = tokenizer.encode(text, add_special_tokens=False).ids
            if not token_ids:
                continue
            token_ids = [bos_id, *token_ids, eos_id]

            for start in range(0, len(token_ids), sequence_length):
                chunk = token_ids[start : start + sequence_length]
                row = np.full(sequence_length, pad_id, dtype=np.int32)
                row[: len(chunk)] = chunk
                row.tofile(target_file)
                counts[f"{article_key}_chunks"] += 1

    if counts["train_chunks"] == 0:
        raise RuntimeError("No training chunks were produced; check dataset and tokenizer.")
    if counts["validation_chunks"] == 0:
        raise RuntimeError(
            "No validation chunks were produced; increase --max-articles or change the split."
        )
    return counts
