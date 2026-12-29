from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cdlm.encoder.data import (
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
    is_validation_article,
    train_bpe_tokenizer,
    write_token_chunks,
)


class FakeTokenizer:
    def __init__(self) -> None:
        self.special = {
            PAD_TOKEN: 0,
            UNK_TOKEN: 1,
            BOS_TOKEN: 2,
            EOS_TOKEN: 3,
        }

    def token_to_id(self, token: str) -> int | None:
        return self.special.get(token)

    def encode(self, text: str, add_special_tokens: bool = False):
        # Stable non-special IDs for deterministic unit tests.
        ids = [4 + (sum(map(ord, word)) % 20) for word in text.split()]
        return SimpleNamespace(ids=ids)


def test_validation_assignment_is_stable_and_respects_percent() -> None:
    assert is_validation_article("article-123") == is_validation_article("article-123")
    assert is_validation_article("article-123", validation_percent=1) in (True, False)
    with pytest.raises(ValueError, match="between 1 and 49"):
        is_validation_article("x", validation_percent=50)


def test_write_token_chunks_creates_separate_fixed_length_splits(tmp_path: Path) -> None:
    validation_id = next(
        f"validation-{index}"
        for index in range(10_000)
        if is_validation_article(f"validation-{index}")
    )
    train_id = next(
        f"train-{index}"
        for index in range(10_000)
        if not is_validation_article(f"train-{index}")
    )
    records = [
        {"id": train_id, "title": "Training article", "text": "one two three four five six"},
        {"id": validation_id, "title": "Validation article", "text": "alpha beta gamma delta epsilon zeta"},
    ]

    counts = write_token_chunks(
        records,
        FakeTokenizer(),
        tmp_path,
        sequence_length=4,
        validation_percent=5,
        max_articles=10,
    )

    assert counts["articles_seen"] == 2
    assert counts["train_articles"] == 1
    assert counts["validation_articles"] == 1
    assert counts["train_chunks"] > 0
    assert counts["validation_chunks"] > 0

    train_rows = np.fromfile(tmp_path / "train.bin", dtype=np.int32).reshape(-1, 4)
    validation_rows = np.fromfile(tmp_path / "validation.bin", dtype=np.int32).reshape(-1, 4)
    assert train_rows.shape[1] == validation_rows.shape[1] == 4
    assert np.all(train_rows[:, 0] != 0)
    assert np.all(validation_rows[:, 0] != 0)


def test_train_bpe_tokenizer_builds_required_special_tokens() -> None:
    pytest.importorskip("tokenizers")
    tokenizer = train_bpe_tokenizer(
        ["Привет, мир! Это тест.", "Русский текст для тестового токенизатора."],
        vocab_size=300,
        min_frequency=1,
    )
    assert tokenizer.token_to_id(PAD_TOKEN) == 0
    assert tokenizer.token_to_id(UNK_TOKEN) == 1
    assert tokenizer.token_to_id(BOS_TOKEN) == 2
    assert tokenizer.token_to_id(EOS_TOKEN) == 3
    assert tokenizer.encode("Проверка токенизатора.").ids
