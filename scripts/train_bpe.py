"""Обучение BPE-токенизатора на русских текстах.

Запуск: python scripts/train_bpe.py --source wikipedia --docs 20000 --vocab 16384
"""
import argparse
import sys
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffusion_lm.bpe import train_bpe
from diffusion_lm.config import DataConfig
from diffusion_lm.data import iter_texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="wikipedia", choices=["wikipedia", "local"])
    ap.add_argument("--local-txt", default="")
    ap.add_argument("--docs", type=int, default=20000, help="сколько статей/абзацев взять")
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--out", default="data/tokenizer_ru.json")
    args = ap.parse_args()

    cfg = DataConfig(source=args.source, local_txt=args.local_txt)
    texts = islice(iter_texts(cfg), args.docs)
    print(f"Обучаю BPE (vocab={args.vocab}) на {args.docs} текстах из {args.source}...")
    tok = train_bpe(texts, vocab_size=args.vocab, save_path=args.out)
    sample = "Привет, мир! Это проверка токенизатора для русской языковой модели."
    enc = tok.encode(sample)
    print(f"Сохранено: {args.out}")
    print(f"Пример: {sample!r}\n  → {len(enc.ids)} токенов: {enc.tokens}")


if __name__ == "__main__":
    main()
