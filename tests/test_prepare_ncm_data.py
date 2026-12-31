import argparse

import pytest

from cdlm.encoder.data import DATASET_CONFIG, DATASET_NAME
from scripts.prepare_ncm_data import validate_reused_tokenizer_metadata


def build_args(**overrides):
    values = {
        "revision": "dataset-revision",
        "validation_percent": 5,
        "shuffle_seed": 42,
        "shuffle_buffer_size": 10_000,
        "max_articles": 20_000,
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
    }
    values.update(overrides)
    return values


def test_reused_tokenizer_metadata_accepts_matching_dataset_and_split():
    validate_reused_tokenizer_metadata(source_metadata(), build_args())


@pytest.mark.parametrize(
    ("field", "requested", "actual"),
    [
        ("dataset_revision", "other-revision", "dataset-revision"),
        ("validation_percent", 10, 5),
        ("shuffle_seed", 7, 42),
        ("shuffle_buffer_size", 2048, 10_000),
        ("max_articles", 10_000, 20_000),
    ],
)
def test_reused_tokenizer_metadata_rejects_dataset_or_split_drift(
    field, requested, actual
):
    metadata = source_metadata(**{field: actual})
    args = build_args(**{field: requested})
    with pytest.raises(ValueError, match="not compatible"):
        validate_reused_tokenizer_metadata(metadata, args)


def test_reused_tokenizer_metadata_requires_full_provenance():
    metadata = source_metadata()
    metadata.pop("dataset_revision")
    with pytest.raises(ValueError, match="not compatible"):
        validate_reused_tokenizer_metadata(metadata, build_args())
