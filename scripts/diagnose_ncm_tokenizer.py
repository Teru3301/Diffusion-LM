#!/usr/bin/env python3
"""Inspect latent variance and codebook assignments from an NCM checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdlm.ncm_tokenizer import NCMTokenizer, NCMTokenizerConfig
from scripts.train_ncm_tokenizer import TokenChunkDataset, choose_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ncm-wikipedia-ru"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--batches", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.batches <= 0:
        parser.error("--batch-size and --batches must be positive")
    return args


def main() -> int:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    device = choose_device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = NCMTokenizerConfig.from_dict(checkpoint["config"])
    model = NCMTokenizer(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    dataset = TokenChunkDataset(
        args.data_dir / "train.bin", config.context_length
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    quantizer = model.quantizer
    usage = [
        torch.zeros(book.codebook_size, dtype=torch.long, device=device)
        for book in quantizer.codebooks
    ]
    input_sq_sum = [0.0 for _ in config.levels]
    input_vector_sum = [
        torch.zeros(config.embed_dim, device=device) for _ in config.levels
    ]
    input_vector_count = [0 for _ in config.levels]
    input_value_count = [0 for _ in config.levels]
    input_cross_sum = [
        torch.zeros(config.embed_dim, config.embed_dim, device=device)
        for _ in config.levels
    ]
    baseline_usage = [
        torch.zeros(book.codebook_size, dtype=torch.long, device=device)
        for book in quantizer.codebooks
    ]
    baseline_codebooks = [
        torch.randn_like(book.embedding.float()) for book in quantizer.codebooks
    ]
    nearest_margin_sum = [0.0 for _ in config.levels]
    nearest_sample_count = [0 for _ in config.levels]
    feature_sq_sum = 0.0
    feature_value_count = 0
    position_std_sum = 0.0
    position_std_count = 0
    batches_seen = 0

    with torch.inference_mode():
        for input_ids in loader:
            if batches_seen >= args.batches:
                break
            input_ids = input_ids.to(device)
            attention_mask = input_ids.ne(config.pad_token_id)
            padding_mask = ~attention_mask
            features = model.encoder(input_ids, padding_mask).float()

            valid_features = features[attention_mask]
            if valid_features.numel():
                feature_sq_sum += float(valid_features.square().sum().item())
                feature_value_count += valid_features.numel()
            for row in range(features.shape[0]):
                row_features = features[row, attention_mask[row]]
                if row_features.shape[0] > 1:
                    position_std_sum += float(row_features.std(dim=0).mean().item())
                    position_std_count += 1

            residual = features.detach().clone()
            for level_index, level_length in enumerate(config.levels):
                level_input = quantizer._downsample(residual, level_length)
                level_valid = quantizer._resize_valid_mask(
                    attention_mask, level_length
                )
                valid_vectors = level_input[level_valid]
                if valid_vectors.numel():
                    input_sq_sum[level_index] += float(
                        valid_vectors.square().sum().item()
                    )
                    input_vector_sum[level_index] += valid_vectors.sum(dim=0)
                    input_cross_sum[level_index] += valid_vectors.t() @ valid_vectors
                    input_vector_count[level_index] += valid_vectors.shape[0]
                    input_value_count[level_index] += valid_vectors.numel()

                book = quantizer.codebooks[level_index]
                flat = level_input.reshape(-1, config.embed_dim)
                distances = book._distances(flat)
                indices = distances.argmin(dim=-1).view(
                    input_ids.shape[0], level_length
                )
                valid_indices = indices[level_valid]
                usage[level_index] += torch.bincount(
                    valid_indices, minlength=book.codebook_size
                )

                # Compare the checkpoint codebook with an independent random
                # standard-normal codebook on exactly the same latent vectors.
                valid_flat = flat[level_valid.reshape(-1)]
                baseline = baseline_codebooks[level_index]
                baseline_distances = (
                    valid_flat.square().sum(dim=1, keepdim=True)
                    + baseline.square().sum(dim=1).unsqueeze(0)
                    - 2.0 * valid_flat @ baseline.t()
                )
                baseline_indices = baseline_distances.argmin(dim=-1)
                baseline_usage[level_index] += torch.bincount(
                    baseline_indices, minlength=book.codebook_size
                )
                if valid_flat.shape[0] and book.codebook_size >= 2:
                    nearest_two = book._distances(valid_flat).topk(
                        2, dim=-1, largest=False
                    ).values
                    nearest_margin_sum[level_index] += float(
                        (nearest_two[:, 1] - nearest_two[:, 0]).sum().item()
                    )
                    nearest_sample_count[level_index] += valid_flat.shape[0]

                quantized = F.embedding(indices, book.embedding)
                quantized = quantized.masked_fill(
                    ~level_valid.unsqueeze(-1), 0.0
                )
                contribution = quantizer._level_contribution(
                    quantized,
                    level_index,
                    valid_mask=attention_mask,
                )
                residual = residual - contribution

            batches_seen += 1

    print(f"device: {device}; batches: {batches_seen}; samples: {batches_seen * args.batch_size}")
    if feature_value_count:
        feature_rms = (feature_sq_sum / feature_value_count) ** 0.5
        print(f"encoder feature RMS: {feature_rms:.6f}")
    if position_std_count:
        print(
            "mean within-sequence feature std: "
            f"{position_std_sum / position_std_count:.6f}"
        )

    print("\nPer-level diagnostics:")
    for index, (level, book, counts, baseline_counts) in enumerate(
        zip(config.levels, quantizer.codebooks, usage, baseline_usage), 1
    ):
        used = int((counts > 0).sum().item())
        total = int(counts.sum().item())
        probabilities = counts.float() / max(total, 1)
        nonzero = probabilities > 0
        perplexity = torch.exp(
            -(probabilities[nonzero] * probabilities[nonzero].log()).sum()
        ).item() if bool(nonzero.any()) else 0.0
        max_share = float(probabilities.max().item()) if total else 0.0

        embedding_norms = book.embedding.float().norm(dim=-1)
        codebook_rms = float(
            book.embedding.float().square().mean().sqrt().item()
        )
        value_count = input_value_count[index - 1]
        input_rms = (
            (input_sq_sum[index - 1] / value_count) ** 0.5
            if value_count
            else 0.0
        )
        vector_count = input_vector_count[index - 1]
        if vector_count:
            mean_vector = input_vector_sum[index - 1] / vector_count
            input_mean_rms = float(mean_vector.square().mean().sqrt().item())
            centered_sq = max(
                input_rms * input_rms - input_mean_rms * input_mean_rms, 0.0
            )
            input_centered_rms = centered_sq ** 0.5
            mean_to_centered = input_mean_rms / max(input_centered_rms, 1e-12)

            covariance = (
                input_cross_sum[index - 1] / vector_count
                - torch.outer(mean_vector, mean_vector)
            )
            eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0.0)
            eigen_prob = eigenvalues / eigenvalues.sum().clamp_min(1e-12)
            eigen_nonzero = eigen_prob > 0
            input_effective_rank = torch.exp(
                -(eigen_prob[eigen_nonzero] * eigen_prob[eigen_nonzero].log()).sum()
            ).item()
            input_top_eigen_share = eigen_prob.max().item()
        else:
            input_mean_rms = 0.0
            input_centered_rms = 0.0
            mean_to_centered = 0.0
            input_effective_rank = 0.0
            input_top_eigen_share = 0.0

        embedding = book.embedding.float()
        embedding_mean = embedding.mean(dim=0)
        embedding_centered = embedding - embedding_mean
        codebook_centered_rms = embedding_centered.square().mean().sqrt().item()
        codebook_mean_rms = embedding_mean.square().mean().sqrt().item()
        codebook_cov = embedding_centered.t() @ embedding_centered / book.codebook_size
        codebook_eigenvalues = torch.linalg.eigvalsh(codebook_cov).clamp_min(0.0)
        codebook_prob = codebook_eigenvalues / codebook_eigenvalues.sum().clamp_min(1e-12)
        codebook_nonzero = codebook_prob > 0
        codebook_effective_rank = torch.exp(
            -(codebook_prob[codebook_nonzero] * codebook_prob[codebook_nonzero].log()).sum()
        ).item()
        baseline_used = int((baseline_counts > 0).sum().item())
        baseline_prob = baseline_counts.float() / baseline_counts.sum().clamp_min(1)
        baseline_nonzero = baseline_prob > 0
        baseline_perplexity = torch.exp(
            -(baseline_prob[baseline_nonzero] * baseline_prob[baseline_nonzero].log()).sum()
        ).item() if bool(baseline_nonzero.any()) else 0.0
        mean_margin = (
            nearest_margin_sum[index - 1] / nearest_sample_count[index - 1]
            if nearest_sample_count[index - 1]
            else 0.0
        )
        print(
            f"L{index:02d} len={level:3d} "
            f"vectors={total:6d} used={used:4d}/{book.codebook_size} "
            f"ppl={perplexity:7.2f} max_share={max_share:6.3f} "
            f"random_used={baseline_used:4d} random_ppl={baseline_perplexity:7.2f} "
            f"input_rms={input_rms:7.4f} mean/centered={mean_to_centered:6.2f} "
            f"input_rank={input_effective_rank:6.1f}/{config.embed_dim} "
            f"top_eig={input_top_eigen_share:5.3f} "
            f"book_centered_rms={codebook_centered_rms:7.4f} "
            f"book_rank={codebook_effective_rank:6.1f}/{config.embed_dim} "
            f"mean_margin={mean_margin:8.4f} "
            f"code_norm[p50,max]=[{embedding_norms.median().item():.3f},"
            f"{embedding_norms.max().item():.3f}]"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
