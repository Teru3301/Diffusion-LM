#!/usr/bin/env python3
"""Compute corpus-level CER/WER on an NCM train/validation split."""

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

from cdlm.ncm_tokenizer import NCMTokenizer, NCMTokenizerConfig
from scripts.train_ncm_tokenizer import TokenChunkDataset, choose_device


RUN_DIR = Path("runs/ncm-russian-tokenizer-kmeans-85000")


def levenshtein(a, b) -> int:
    """Exact Levenshtein distance via bit-parallel DP."""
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


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_levels(value: str) -> list[int]:
    try:
        levels = [int(x.strip()) for x in value.split(",") if x.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Use comma-separated integers, e.g. 8,11,12"
        ) from exc
    if not levels or len(set(levels)) != len(levels) or min(levels) < 1:
        raise argparse.ArgumentTypeError("Levels must be unique positive integers")
    return levels


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=RUN_DIR / "checkpoints/latest.pt")
    parser.add_argument("--data-dir", type=Path, default=Path("data/ncm-wikipedia-ru"))
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--levels", type=parse_levels, default=[8, 11, 12])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=0,
                        help="0 evaluates the complete split")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="none")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.num_workers < 0 or args.max_batches < 0:
        parser.error("--batch-size must be positive; worker/batch limits non-negative")
    return args


def main():
    args = parse_args()
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    metadata_path = args.data_dir / "metadata.json"
    tokenizer_path = args.data_dir / "tokenizer.json"
    split_path = args.data_dir / f"{args.split}.bin"
    for path in (metadata_path, tokenizer_path, split_path):
        if not path.is_file():
            raise SystemExit(f"Required data file not found: {path}")

    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = NCMTokenizerConfig.from_dict(checkpoint["config"])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    pad_id = int(metadata["token_ids"]["[PAD]"])
    if int(metadata["sequence_length"]) != config.context_length:
        raise SystemExit("Dataset sequence length does not match checkpoint")
    if int(metadata["vocab_size"]) != config.vocab_size:
        raise SystemExit("Dataset vocabulary does not match checkpoint")
    if pad_id != config.pad_token_id:
        raise SystemExit("Dataset PAD ID does not match checkpoint")
    if any(level > len(config.levels) for level in args.levels):
        raise SystemExit(f"Checkpoint has only {len(config.levels)} levels")

    model = NCMTokenizer(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    tokenizer = HFTokenizer.from_file(str(tokenizer_path))
    dataset = TokenChunkDataset(split_path, config.context_length)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, drop_last=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    amp_enabled = (
        args.amp == "bf16" and device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )
    if args.amp == "bf16" and device.type == "cuda" and not amp_enabled:
        print("BF16 unsupported; falling back to FP32.", file=sys.stderr)

    totals = {
        level: {
            "char_edits": 0, "word_edits": 0, "reference_chars": 0,
            "reference_words": 0, "exact_sequences": 0, "sequences": 0,
            "sentence_cer_sum": 0.0, "sentence_wer_sum": 0.0,
            "worst_examples": [],
        } for level in args.levels
    }

    print(
        f"step={checkpoint.get('global_step', -1)} device={device} "
        f"split={args.split} sequences={len(dataset)} "
        f"levels={args.levels} bf16={amp_enabled}"
    )
    batches_seen = sequences_seen = 0

    with torch.inference_mode():
        for batch_index, ids in enumerate(loader):
            if args.max_batches and batch_index >= args.max_batches:
                break
            ids = ids.to(device, non_blocking=True)
            mask = ids.ne(pad_id)
            amp_context = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if amp_enabled else nullcontext()
            )
            with amp_context:
                # Encode once; decode only the requested hierarchy prefixes.
                packed_codes = model.encode(ids, mask)
                references = [
                    normalize(tokenizer.decode(
                        ids[row][mask[row]].tolist(), skip_special_tokens=True
                    ))
                    for row in range(ids.shape[0])
                ]
                for level in args.levels:
                    logits = model.decode(
                        packed_codes, num_levels=level, attention_mask=mask
                    )
                    predicted_ids = logits.argmax(dim=-1)
                    bucket = totals[level]
                    for row, reference in enumerate(references):
                        hypothesis = normalize(tokenizer.decode(
                            predicted_ids[row][mask[row]].tolist(),
                            skip_special_tokens=True,
                        ))
                        ref_words = reference.split()
                        hyp_words = hypothesis.split()
                        char_edits = levenshtein(reference, hypothesis)
                        word_edits = levenshtein(ref_words, hyp_words)
                        ref_chars = len(reference)
                        ref_word_count = len(ref_words)

                        bucket["char_edits"] += char_edits
                        bucket["word_edits"] += word_edits
                        bucket["reference_chars"] += ref_chars
                        bucket["reference_words"] += ref_word_count
                        bucket["exact_sequences"] += int(reference == hypothesis)
                        bucket["sequences"] += 1
                        bucket["sentence_cer_sum"] += char_edits / max(1, ref_chars)
                        bucket["sentence_wer_sum"] += word_edits / max(1, ref_word_count)
                        if ref_chars:
                            bucket["worst_examples"].append({
                                "dataset_index": batch_index * args.batch_size + row,
                                "cer": char_edits / ref_chars,
                                "wer": word_edits / max(1, ref_word_count),
                                "reference": reference,
                                "hypothesis": hypothesis,
                            })

            batches_seen += 1
            sequences_seen += ids.shape[0]
            if batches_seen % 100 == 0:
                print(f"processed {sequences_seen}/{len(dataset)} sequences")

    level_results = {}
    for level, bucket in totals.items():
        count = bucket["sequences"]
        worst = sorted(
            bucket["worst_examples"],
            key=lambda item: (item["wer"], item["cer"]),
            reverse=True,
        )[:20]
        level_results[str(level)] = {
            "sequences": count,
            "reference_chars": bucket["reference_chars"],
            "reference_words": bucket["reference_words"],
            "char_edits": bucket["char_edits"],
            "word_edits": bucket["word_edits"],
            "corpus_cer": bucket["char_edits"] / max(1, bucket["reference_chars"]),
            "corpus_wer": bucket["word_edits"] / max(1, bucket["reference_words"]),
            "mean_sentence_cer": bucket["sentence_cer_sum"] / max(1, count),
            "mean_sentence_wer": bucket["sentence_wer_sum"] / max(1, count),
            "exact_sequences": bucket["exact_sequences"],
            "exact_sequence_accuracy": bucket["exact_sequences"] / max(1, count),
            "worst_examples_by_wer": worst,
        }

    result = {
        "event": "ncm_text_reconstruction_metrics",
        "checkpoint": str(args.checkpoint),
        "global_step": int(checkpoint.get("global_step", -1)),
        "split": args.split,
        "device": str(device),
        "amp_bf16": amp_enabled,
        "batches_evaluated": batches_seen,
        "sequences_evaluated": sequences_seen,
        "normalization": (
            "Unicode NFC; whitespace collapsed to one space; leading/trailing "
            "whitespace stripped; case-sensitive; punctuation retained; "
            "words split on whitespace."
        ),
        "metric_definitions": {
            "corpus_cer": "total character Levenshtein edits / reference characters",
            "corpus_wer": "total word Levenshtein edits / reference words",
            "mean_sentence_cer": "unweighted mean of per-sequence CER",
            "mean_sentence_wer": "unweighted mean of per-sequence WER",
        },
        "levels": level_results,
    }

    output_path = args.output or (
        args.checkpoint.parent.parent
        / f"full-validation-text-metrics-{args.checkpoint.stem}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nRESULTS")
    print("level  corpus_CER  corpus_WER  exact_sequence_accuracy")
    for level, metrics in level_results.items():
        print(
            f"{level:>5}  {metrics['corpus_cer']:>9.3%}  "
            f"{metrics['corpus_wer']:>9.3%}  "
            f"{metrics['exact_sequence_accuracy']:>9.3%}"
        )
    print(f"\nSaved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
