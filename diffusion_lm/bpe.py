"""BPE-токенизатор для русских текстов (обучаем свой, byte-level)."""
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["[PAD]", "[BOS]", "[EOS]", "[MASK]"]
PAD_ID, BOS_ID, EOS_ID, MASK_ID = 0, 1, 2, 3


def train_bpe(texts, vocab_size: int = 16384, save_path: str | Path = "data/tokenizer_ru.json") -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts, trainer=trainer)
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))
    return tok


def load_bpe(path: str | Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))
