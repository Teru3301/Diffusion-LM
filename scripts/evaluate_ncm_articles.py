#!/usr/bin/env python3
"""Evaluate NCM reconstruction on complete source articles, independent of chunk size."""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tokenizers import Tokenizer as HFTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdlm.encoder.data import article_text, is_validation_article, load_wikipedia_stream
from cdlm.ncm_tokenizer import NCMTokenizer, NCMTokenizerConfig
from scripts.train_ncm_tokenizer import choose_device


def normalize(text: str) -> str:
    """Apply the same whitespace and Unicode normalization to reference and hypothesis."""
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def levenshtein(a, b) -> int:
    """Exact Levenshtein distance using a bit-parallel algorithm."""
    if len(a) < len(b):
        a, b = b, a
    width = len(b)
    if not width:
        return len(a)
    mask = (1 << width) - 1
    eq_masks = {}
    for i, item in enumerate(b):
        eq_masks[item] = eq_masks.get(item, 0) | (1 << i)
    positive, negative, score = mask, 0, width
    high_bit = 1 << (width - 1)
    for item in a:
        equal = eq_masks.get(item, 0)
        x = equal | negative
        d0 = (((x & positive) + positive) ^ positive) | x
        hp = (negative | ~(d0 | positive)) & mask
        hn = positive & d0
        if hp & high_bit:
            score += 1
        elif hn & high_bit:
            score -= 1
        hp = ((hp << 1) | 1) & mask
        hn = (hn << 1) & mask
        positive = (hn | ~(d0 | hp)) & mask
        negative = hp & d0
    return score


def chunk_token_ids(token_ids: list[int], context_length: int) -> list[list[int]]:
    """Split one article's BOS...EOS stream without injecting extra boundary tokens."""
    if context_length <= 0:
        raise ValueError("context_length must be positive")
    return [
        token_ids[start : start + context_length]
        for start in range(0, len(token_ids), context_length)
    ]


def parse_levels(value: str) -> list[int]:
    try:
        levels = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use comma-separated positive level numbers") from exc
    if not levels or len(set(levels)) != len(levels) or min(levels) < 1:
        raise argparse.ArgumentTypeError("Levels must be unique positive integers")
    return levels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ncm-wikipedia-ru-128"))
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--levels", type=parse_levels, default=[12])
    parser.add_argument(
        "--max-articles",
        type=int,
        default=0,
        help="Article limit; 0 evaluates the full article range recorded in metadata.",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Chunks per model forward.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.max_articles < 0 or args.batch_size <= 0:
        parser.error("--max-articles must be non-negative and --batch-size must be positive")
    return args


def score_text(reference: str, hypothesis: str) -> dict[str, float | int]:
    reference = normalize(reference)
    hypothesis = normalize(hypothesis)
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()
    char_edits = levenshtein(reference, hypothesis)
    word_edits = levenshtein(reference_words, hypothesis_words)
    reference_chars = len(reference)
    reference_word_count = len(reference_words)
    return {
        "char_edits": char_edits,
        "word_edits": word_edits,
        "reference_chars": reference_chars,
        "reference_words": reference_word_count,
        "cer": char_edits / max(1, reference_chars),
        "wer": word_edits / max(1, reference_word_count),
        "exact": int(reference == hypothesis),
    }


@torch.inference_mode()
def reconstruct_article(
    model: NCMTokenizer,
    tokenizer: HFTokenizer,
    text: str,
    *,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    batch_size: int,
    device: torch.device,
    amp_enabled: bool,
    levels: list[int],
) -> dict[int, str]:
    """Reconstruct one complete article while resetting positions at model context boundaries."""
    config = model.config
    content_ids = tokenizer.encode(text, add_special_tokens=False).ids
    if not content_ids:
        return {level: "" for level in levels}
    token_ids = [bos_id, *content_ids, eos_id]
    chunks = chunk_token_ids(token_ids, config.context_length)
    predictions = {level: [] for level in levels}

    for start in range(0, len(chunks), batch_size):
        batch_chunks = chunks[start : start + batch_size]
        input_ids = torch.full(
            (len(batch_chunks), config.context_length),
            pad_id,
            dtype=torch.long,
            device=device,
        )
        attention_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for row, chunk in enumerate(batch_chunks):
            length = len(chunk)
            input_ids[row, :length] = torch.tensor(chunk, dtype=torch.long, device=device)
            attention_mask[row, :length] = True

        amp_context = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if amp_enabled
            else nullcontext()
        )
        with amp_context:
            packed_codes = model.encode(input_ids, attention_mask)
            for level in levels:
                logits = model.decode(
                    packed_codes,
                    num_levels=level,
                    attention_mask=attention_mask,
                )
                predicted = logits.argmax(dim=-1)
                for row, chunk in enumerate(batch_chunks):
                    predictions[level].extend(
                        predicted[row, : len(chunk)].tolist()
                    )

    return {
        level: tokenizer.decode(ids, skip_special_tokens=True)
        for level, ids in predictions.items()
    }


def main() -> int:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    metadata_path = args.data_dir / "metadata.json"
    tokenizer_path = args.data_dir / "tokenizer.json"
    if not metadata_path.is_file() or not tokenizer_path.is_file():
        raise SystemExit(
            f"{args.data_dir} must contain metadata.json and tokenizer.json"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    max_articles = args.max_articles or int(metadata["max_articles"])

    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = NCMTokenizerConfig.from_dict(checkpoint["config"])
    checkpoint_metadata = checkpoint.get("data_metadata", {})
    for key in (
        "dataset_revision",
        "validation_percent",
        "shuffle_seed",
        "shuffle_buffer_size",
        "max_articles",
    ):
        if key in checkpoint_metadata and checkpoint_metadata[key] != metadata.get(key):
            raise SystemExit(
                f"Checkpoint/data article-selection mismatch for {key}: "
                f"{checkpoint_metadata[key]!r} != {metadata.get(key)!r}"
            )
    if "token_ids" in checkpoint_metadata and checkpoint_metadata["token_ids"] != metadata["token_ids"]:
        raise SystemExit("Checkpoint and evaluation data special-token IDs differ.")
    tokenizer = HFTokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise SystemExit("BPE vocabulary size does not match checkpoint")
    if int(metadata["vocab_size"]) != config.vocab_size:
        raise SystemExit("Dataset metadata vocabulary size does not match checkpoint")

    token_ids = metadata["token_ids"]
    pad_id = int(token_ids["[PAD]"])
    bos_id = int(token_ids["[BOS]"])
    eos_id = int(token_ids["[EOS]"])
    if pad_id != config.pad_token_id:
        raise SystemExit("Dataset PAD token ID does not match checkpoint")
    for special, expected in (("[PAD]", pad_id), ("[BOS]", bos_id), ("[EOS]", eos_id)):
        if tokenizer.token_to_id(special) != expected:
            raise SystemExit(f"Tokenizer special-token ID mismatch for {special}")
    if any(level > config.num_levels for level in args.levels):
        raise SystemExit(f"Checkpoint has only {config.num_levels} hierarchy levels")

    model = NCMTokenizer(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    amp_enabled = (
        args.amp == "bf16" and device.type == "cuda" and torch.cuda.is_bf16_supported()
    )
    if args.amp == "bf16" and device.type == "cuda" and not amp_enabled:
        print("BF16 unsupported; falling back to FP32.", file=sys.stderr)

    stream = load_wikipedia_stream(
        metadata["dataset_revision"],
        shuffle_seed=int(metadata["shuffle_seed"]),
        shuffle_buffer_size=int(metadata["shuffle_buffer_size"]),
    )
    totals = {
        level: {
            "char_edits": 0,
            "word_edits": 0,
            "reference_chars": 0,
            "reference_words": 0,
            "exact_articles": 0,
            "articles": 0,
            "article_cer_sum": 0.0,
            "article_wer_sum": 0.0,
            "worst_examples": [],
        }
        for level in args.levels
    }

    articles_seen = 0
    articles_evaluated = 0
    reference_tokens = 0
    for record in stream:
        if articles_seen >= max_articles:
            break
        articles_seen += 1
        text = article_text(record)
        if not text:
            continue
        article_id = record.get("id") or record.get("url") or articles_seen
        is_validation = is_validation_article(
            article_id, int(metadata["validation_percent"])
        )
        if (args.split == "validation") != is_validation:
            continue

        content_ids = tokenizer.encode(text, add_special_tokens=False).ids
        if not content_ids:
            continue
        reference_tokens += len(content_ids) + 2
        hypotheses = reconstruct_article(
            model,
            tokenizer,
            text,
            bos_id=bos_id,
            eos_id=eos_id,
            pad_id=pad_id,
            batch_size=args.batch_size,
            device=device,
            amp_enabled=amp_enabled,
            levels=args.levels,
        )
        articles_evaluated += 1

        for level, hypothesis in hypotheses.items():
            score = score_text(text, hypothesis)
            bucket = totals[level]
            bucket["char_edits"] += int(score["char_edits"])
            bucket["word_edits"] += int(score["word_edits"])
            bucket["reference_chars"] += int(score["reference_chars"])
            bucket["reference_words"] += int(score["reference_words"])
            bucket["exact_articles"] += int(score["exact"])
            bucket["articles"] += 1
            bucket["article_cer_sum"] += float(score["cer"])
            bucket["article_wer_sum"] += float(score["wer"])
            if score["reference_chars"]:
                bucket["worst_examples"].append(
                    {
                        "article_id": str(article_id),
                        "cer": float(score["cer"]),
                        "wer": float(score["wer"]),
                        "reference": normalize(text)[:500],
                        "hypothesis": normalize(hypothesis)[:500],
                    }
                )
                bucket["worst_examples"] = sorted(
                    bucket["worst_examples"],
                    key=lambda item: (item["wer"], item["cer"]),
                    reverse=True,
                )[:10]

        if articles_evaluated % 100 == 0:
            print(
                f"evaluated {articles_evaluated} articles "
                f"from {articles_seen}/{max_articles} source records"
            )

    expected_articles = int(metadata[f"{args.split}_articles"])
    if args.max_articles == 0 and articles_evaluated != expected_articles:
        raise RuntimeError(
            f"Article selection mismatch: evaluated {articles_evaluated}, "
            f"metadata records {expected_articles}. Check dataset revision/shuffle settings."
        )

    level_results = {}
    for level, bucket in totals.items():
        count = bucket["articles"]
        level_results[str(level)] = {
            "articles": count,
            "reference_tokens_with_bos_eos": reference_tokens,
            "reference_chars": bucket["reference_chars"],
            "reference_words": bucket["reference_words"],
            "char_edits": bucket["char_edits"],
            "word_edits": bucket["word_edits"],
            "corpus_cer": bucket["char_edits"] / max(1, bucket["reference_chars"]),
            "corpus_wer": bucket["word_edits"] / max(1, bucket["reference_words"]),
            "mean_article_cer": bucket["article_cer_sum"] / max(1, count),
            "mean_article_wer": bucket["article_wer_sum"] / max(1, count),
            "exact_articles": bucket["exact_articles"],
            "exact_article_accuracy": bucket["exact_articles"] / max(1, count),
            "worst_examples_by_wer": bucket["worst_examples"],
        }

    result = {
        "event": "ncm_article_reconstruction_metrics",
        "checkpoint": str(args.checkpoint),
        "global_step": int(checkpoint.get("global_step", -1)),
        "model_context_length": config.context_length,
        "split": args.split,
        "dataset_revision": metadata["dataset_revision"],
        "max_source_articles": max_articles,
        "source_articles_seen": articles_seen,
        "articles_evaluated": articles_evaluated,
        "reference_tokens_with_bos_eos": reference_tokens,
        "device": str(device),
        "amp_bf16": amp_enabled,
        "tokenizer_reused": bool(metadata.get("tokenizer_reused", False)),
        "normalization": (
            "Unicode NFC; whitespace collapsed to one space; leading/trailing "
            "whitespace stripped; case-sensitive; punctuation retained; "
            "words split on whitespace."
        ),
        "metric_definitions": {
            "corpus_cer": "total article-level character Levenshtein edits / reference characters",
            "corpus_wer": "total article-level word Levenshtein edits / reference words",
            "exact_article_accuracy": "fraction of complete articles reconstructed exactly",
        },
        "levels": level_results,
    }
    output_path = args.output or (
        args.checkpoint.parent.parent
        / f"full-validation-article-metrics-{args.checkpoint.stem}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("level  corpus_CER  corpus_WER  exact_article_accuracy")
    for level, metrics in level_results.items():
        print(
            f"{level:>5}  {metrics['corpus_cer']:>9.3%}  "
            f"{metrics['corpus_wer']:>9.3%}  "
            f"{metrics['exact_article_accuracy']:>9.3%}"
        )
    print(f"\nEvaluated {articles_evaluated} complete articles.")
    print(f"Saved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
