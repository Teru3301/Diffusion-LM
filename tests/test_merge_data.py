import numpy as np
import pytest
import torch

from cdlm.merge.data import (
    SentenceSequenceDataset,
    collate_sentence_batch,
    split_sentences,
)


def test_split_sentences_uses_sentence_punctuation():
    sentences = split_sentences("Первое предложение. Второе предложение! Третье?")
    assert sentences == ["Первое предложение.", "Второе предложение!", "Третье?"]


def test_split_sentences_handles_empty_and_whitespace():
    assert split_sentences("  \n\t ") == []
    assert split_sentences("Одна строка без точки") == ["Одна строка без точки"]


def test_sentence_sequence_dataset_reads_variable_length_rows(tmp_path):
    tokens = np.asarray([1, 10, 2, 1, 11, 12, 2], dtype=np.int32)
    index = np.asarray([[0, 3], [3, 4]], dtype=np.int64)
    tokens.tofile(tmp_path / "train.bin")
    index.tofile(tmp_path / "train.idx")

    dataset = SentenceSequenceDataset(tmp_path, "train")

    assert len(dataset) == 2
    assert dataset[0].tolist() == [1, 10, 2]
    assert dataset[1].tolist() == [1, 11, 12, 2]


def test_collate_pads_to_fixed_context_length():
    rows = [torch.tensor([1, 10, 2]), torch.tensor([1, 11, 12, 2])]
    batch = collate_sentence_batch(rows, pad_token_id=0, context_length=6)
    assert batch.shape == (2, 6)
    assert batch.tolist() == [[1, 10, 2, 0, 0, 0], [1, 11, 12, 2, 0, 0]]


def test_collate_rejects_overlong_sentence():
    with pytest.raises(ValueError, match="no longer than"):
        collate_sentence_batch(
            [torch.arange(5)], pad_token_id=0, context_length=4
        )
