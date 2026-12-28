"""Данные: русские тексты → BPE → чанки фиксированной длины."""
import re

import torch
from torch.utils.data import IterableDataset

from .bpe import EOS_ID, load_bpe

_WIKI_NOISE = re.compile(
    r"^(={2,}.*={2,}|thumb\|.*|Файл:.*|Категория:.*|\{\{.*|\|\}.*)$", re.MULTILINE
)


def clean_wiki(text: str) -> str:
    text = _WIKI_NOISE.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def iter_texts(cfg):
    if cfg.source == "local":
        raw = open(cfg.local_txt, encoding="utf-8").read()
        for para in raw.split("\n\n"):
            if para.strip():
                yield para
    elif cfg.source == "wikipedia":
        from datasets import load_dataset

        ds = load_dataset(
            "wikimedia/wikipedia", cfg.wiki_config, split="train", streaming=True
        )
        for row in ds:
            text = clean_wiki(row["text"])
            if len(text) > 200:
                yield text
    else:
        raise ValueError(f"Неизвестный источник данных: {cfg.source}")


class ChunkDataset(IterableDataset):
    """Кодирует тексты BPE, склеивает через [EOS] и режет на чанки seq_len.

    source=synthetic — случайные токены (смоук-тесты без сети и BPE).
    """

    def __init__(self, data_cfg, vocab_size: int):
        self.cfg = data_cfg
        self.vocab_size = vocab_size
        self.tok = None if data_cfg.source == "synthetic" else load_bpe(data_cfg.tokenizer_path)

    def __iter__(self):
        L = self.cfg.seq_len
        if self.cfg.source == "synthetic":
            g = torch.Generator().manual_seed(123)
            while True:
                yield torch.randint(4, self.vocab_size, (L,), generator=g)
            return
        buf: list[int] = []
        for text in iter_texts(self.cfg):
            buf.extend(self.tok.encode(text).ids)
            buf.append(EOS_ID)
            while len(buf) >= L:
                yield torch.tensor(buf[:L], dtype=torch.long)
                buf = buf[L:]
