import argparse
import json

import pytest

from cdlm.encoder.data import DATASET_CONFIG, DATASET_NAME
from scripts.prepare_ncm_data import (
    load_reused_tokenizer,
    validate_reused_tokenizer_metadata,
)


def build_args(**overrides):
    values = {
        "revision": "dataset-revision",
        "validation_percent": 5,
        "shuffle_seed": 42,
        "shuffle_buffer_size": 10_000,
        "max_articles": 20_000,
        "vocab_size": 16_000,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def source_metadata(**overrides):
    values = {
        "dataset_name": DATASET_NAME,
        "dataset_config": DATASET_CONFIG,
        "dataset_revision": "dataset-revision",
        "source_split": "train",
        "source_language": "ru",
        "validation_percent": 5,
        "shuffle_seed": 42,
        "shuffle_buffer_size": 10_000,
        "max_articles": 20_000,
        "vocab_size": 16_000,
    }
    values.update(overrides)
    return values


def test_reused_tokenizer_metadata_accepts_matching_dataset_and_split():
    validate_reused_tokenizer_metadata(source_metadata(), build_args())


@pytest.mark.parametrize(
    ("metadata_field", "args_field", "requested", "actual"),
    [
        ("dataset_revision", "revision", "other-revision", "dataset-revision"),
        ("validation_percent", "validation_percent", 10, 5),
        ("shuffle_seed", "shuffle_seed", 7, 42),
        ("shuffle_buffer_size", "shuffle_buffer_size", 2048, 10_000),
        ("max_articles", "max_articles", 10_000, 20_000),
    ],
)
def test_reused_tokenizer_metadata_rejects_dataset_or_split_drift(
    metadata_field, args_field, requested, actual
):
    metadata = source_metadata(**{metadata_field: actual})
    args = build_args(**{args_field: requested})
    with pytest.raises(ValueError, match="not compatible"):
        validate_reused_tokenizer_metadata(metadata, args)


def test_reused_tokenizer_metadata_requires_full_provenance():
    metadata = source_metadata()
    metadata.pop("dataset_revision")
    with pytest.raises(ValueError, match="not compatible"):
        validate_reused_tokenizer_metadata(metadata, build_args())



def test_load_reused_tokenizer_keeps_source_vocabulary_and_special_ids(tmp_path):
    from cdlm.encoder.data import train_bpe_tokenizer

    examples = [
        "Русский текст для проверки повторного использования BPE.",
        "Один и тот же токенизатор нужен для честного сравнения.",
    ]
    tokenizer = train_bpe_tokenizer(examples, vocab_size=512, min_frequency=1)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    actual_vocab_size = tokenizer.get_vocab_size()
    token_ids = {
        "[PAD]": tokenizer.token_to_id("[PAD]"),
        "[UNK]": tokenizer.token_to_id("[UNK]"),
        "[BOS]": tokenizer.token_to_id("[BOS]"),
        "[EOS]": tokenizer.token_to_id("[EOS]"),
    }
    metadata = source_metadata(
        vocab_size=actual_vocab_size,
        token_ids=token_ids,
    )
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    args = build_args(
        vocab_size=actual_vocab_size,
        tokenizer_path=tokenizer_path,
        tokenizer_metadata=None,
    )
    loaded, loaded_metadata, loaded_metadata_path = load_reused_tokenizer(args)

    assert loaded.get_vocab_size() == actual_vocab_size
    assert loaded_metadata["token_ids"] == token_ids
    assert loaded_metadata_path == metadata_path
    assert loaded.token_to_id("[BOS]") == token_ids["[BOS]"]
