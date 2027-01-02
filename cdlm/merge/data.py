"""Sentence-level corpus utilities for Merge experiments."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+")


def split_sentences(text: str) -> list[str]:
    """Split article prose into a conservative sentence list.

    This heuristic deliberately stays dependency-free. It is suitable for the
    first controlled reconstruction experiment, but abbreviations and unusual
    punctuation should be audited in prepared examples.
    """
    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    if not normalized:
        return []
    parts = _SENTENCE_SPLIT.split(normalized)
    return [part.strip() for part in parts if part and part.strip()]


class SentenceSequenceDataset(Dataset):
    """Memory-mapped variable-length tokenized sentences."""

    def __init__(self, data_dir: str | Path, split: str) -> None:
        if split not in ("train", "validation"):
            raise ValueError("split must be 'train' or 'validation'")
        root = Path(data_dir)
        tokens_path = root / f"{split}.bin"
        index_path = root / f"{split}.idx"
        if not tokens_path.is_file() or not index_path.is_file():
            raise FileNotFoundError(
                f"sentence dataset files not found for {split}: {tokens_path}, {index_path}"
            )
        index_bytes = index_path.stat().st_size
        if index_bytes == 0 or index_bytes % (2 * np.dtype(np.int64).itemsize):
            raise RuntimeError(f"invalid sentence index file: {index_path}")
        count = index_bytes // (2 * np.dtype(np.int64).itemsize)
        self.index = np.memmap(index_path, mode="r", dtype=np.int64, shape=(count, 2))
        token_bytes = tokens_path.stat().st_size
        if token_bytes == 0 or token_bytes % np.dtype(np.int32).itemsize:
            raise RuntimeError(f"invalid token data file: {tokens_path}")
        token_count = token_bytes // np.dtype(np.int32).itemsize
        self.tokens = np.memmap(tokens_path, mode="r", dtype=np.int32, shape=(token_count,))

        # Optional for older datasets; the Perceiver Merge trainer requires
        # these per-sentence article IDs so chunks never cross document edges.
        group_path = root / f"{split}.grp"
        self.group_ids = None
        if group_path.is_file():
            group_bytes = group_path.stat().st_size
            expected_bytes = count * np.dtype(np.int64).itemsize
            if group_bytes != expected_bytes:
                raise RuntimeError(f"invalid sentence group index file: {group_path}")
            self.group_ids = np.memmap(
                group_path, mode="r", dtype=np.int64, shape=(count,)
            )

    def __len__(self) -> int:
        return int(self.index.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        start, length = (int(value) for value in self.index[index])
        if start < 0 or length <= 0 or start + length > self.tokens.shape[0]:
            raise RuntimeError(f"corrupt sentence index at row {index}")
        return torch.from_numpy(self.tokens[start : start + length].copy()).long()


def collate_sentence_batch(
    rows: list[torch.Tensor],
    *,
    pad_token_id: int,
    context_length: int,
) -> torch.Tensor:
    """Right-pad a batch to the fixed Fourier tokenizer context length."""
    if not rows:
        raise ValueError("cannot collate an empty sentence batch")
    if context_length <= 0:
        raise ValueError("context_length must be positive")
    if any(row.ndim != 1 or row.numel() > context_length for row in rows):
        raise ValueError("every sentence must be a 1D sequence no longer than context_length")
    padded = pad_sequence(rows, batch_first=True, padding_value=pad_token_id)
    if padded.shape[1] < context_length:
        padded = torch.nn.functional.pad(
            padded, (0, context_length - padded.shape[1]), value=pad_token_id
        )
    return padded[:, :context_length].contiguous()
