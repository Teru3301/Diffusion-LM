#!/usr/bin/env python3
"""Inspect every operation in the learned L1 cascade and its EMA codebook."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdlm.ncm_tokenizer import NCMTokenizer, NCMTokenizerConfig
from scripts.train_ncm_tokenizer import TokenChunkDataset, choose_device


class ActivationStats:
    """Streaming activation statistics with bounded samples for quantiles."""

    def __init__(self, width: int, max_samples: int = 100_000) -> None:
        self.width = width
        self.max_samples = max_samples
        self.count = 0
        self.sum_values = 0.0
        self.sum_squares = 0.0
        self.max_abs = 0.0
        self.channel_squares = torch.zeros(width, dtype=torch.float64)
        self.samples: list[Tensor] = []
        self.rank_samples: list[Tensor] = []

    def add(self, values: Tensor) -> None:
        if values.numel() == 0:
            return
        values = values.detach().float()
        if values.ndim != 2 or values.shape[1] != self.width:
            raise ValueError(f"Expected [N, {self.width}] activation vectors")
        if not bool(torch.isfinite(values).all()):
            raise ValueError("Non-finite activation encountered")
        values64 = values.double()
        self.count += int(values.numel())
        self.sum_values += float(values64.sum().item())
        self.sum_squares += float(values64.square().sum().item())
        self.max_abs = max(self.max_abs, float(values.abs().max().item()))
        self.channel_squares += values64.square().sum(dim=0).cpu()

        rank_take = min(256, values.shape[0])
        if rank_take:
            rank_indices = torch.randperm(values.shape[0], device=values.device)[:rank_take]
            self.rank_samples.append(values[rank_indices].cpu())
            rank_total = sum(item.shape[0] for item in self.rank_samples)
            if rank_total > 8192:
                joined_rank = torch.cat(self.rank_samples, dim=0)
                keep_rank = torch.randperm(joined_rank.shape[0])[:8192]
                self.rank_samples = [joined_rank[keep_rank]]

        flat = values.abs().reshape(-1)
        take = min(2048, flat.numel())
        if take:
            indices = torch.randperm(flat.numel(), device=flat.device)[:take]
            self.samples.append(flat[indices].cpu())
            current = sum(item.numel() for item in self.samples)
            if current > self.max_samples:
                joined = torch.cat(self.samples)
                keep = torch.randperm(joined.numel())[: self.max_samples]
                self.samples = [joined[keep]]

    def finalize(self) -> dict[str, Any]:
        if self.count == 0:
            return {"count": 0}
        mean = self.sum_values / self.count
        rms = math.sqrt(self.sum_squares / self.count)
        variance = max(self.sum_squares / self.count - mean * mean, 0.0)
        channel_rms = (self.channel_squares / max(self.count // self.width, 1)).sqrt()
        sampled = torch.cat(self.samples) if self.samples else torch.empty(0)
        return {
            "vectors": self.count // self.width,
            "scalar_values": self.count,
            "mean": mean,
            "std": math.sqrt(variance),
            "rms": rms,
            "effective_rank_sampled": effective_rank(torch.cat(self.rank_samples, dim=0))
            if self.rank_samples else 0.0,
            "rank_sample_vectors": sum(item.shape[0] for item in self.rank_samples),
            "p50_abs_sampled": float(torch.quantile(sampled, 0.50).item()) if sampled.numel() else 0.0,
            "p99_abs_sampled": float(torch.quantile(sampled, 0.99).item()) if sampled.numel() else 0.0,
            "max_abs": self.max_abs,
            "channel_rms_min": float(channel_rms.min().item()),
            "channel_rms_median": float(channel_rms.median().item()),
            "channel_rms_max": float(channel_rms.max().item()),
        }


def effective_rank(vectors: Tensor) -> float:
    """Entropy effective rank of centered rows in float32."""
    values = vectors.detach().float()
    if values.ndim != 2 or values.shape[0] < 2:
        return 0.0
    centered = values - values.mean(dim=0, keepdim=True)
    covariance = centered.t() @ centered / max(centered.shape[0], 1)
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0.0)
    total = eigenvalues.sum()
    if not bool(torch.isfinite(total)) or float(total.item()) <= 1e-12:
        return 0.0
    probabilities = eigenvalues / total
    probabilities = probabilities[probabilities > 0]
    return float(torch.exp(-(probabilities * probabilities.log()).sum()).item())


def matrix_stats(vectors: Tensor) -> dict[str, Any]:
    values = vectors.detach().float()
    if values.ndim != 2 or values.shape[0] == 0:
        return {"vectors": int(values.shape[0]) if values.ndim else 0}
    norms = values.norm(dim=-1)
    centered = values - values.mean(dim=0, keepdim=True)
    return {
        "vectors": int(values.shape[0]),
        "rms": float(values.square().mean().sqrt().item()),
        "centered_rms": float(centered.square().mean().sqrt().item()),
        "mean_vector_rms": float(values.mean(dim=0).square().mean().sqrt().item()),
        "effective_rank": effective_rank(values),
        "norm_p0": float(torch.quantile(norms, 0.00).item()),
        "norm_p10": float(torch.quantile(norms, 0.10).item()),
        "norm_p50": float(torch.quantile(norms, 0.50).item()),
        "norm_p90": float(torch.quantile(norms, 0.90).item()),
        "norm_p99": float(torch.quantile(norms, 0.99).item()),
        "norm_max": float(norms.max().item()),
        "near_zero_norm_lt_1e-6": int((norms < 1e-6).sum().item()),
    }


def parameter_stats(module: nn.Module) -> dict[str, Any]:
    result: dict[str, Any] = {"module": type(module).__name__}
    if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)):
        weight = module.weight.detach().float()
        if isinstance(module, nn.ConvTranspose1d):
            weight = weight.permute(1, 0, 2)
        out_channels, in_channels, _ = weight.shape
        diagonal = torch.arange(min(out_channels, in_channels), device=weight.device)
        diagonal_values = weight[diagonal, diagonal, :]
        off_mask = torch.ones(
            out_channels, in_channels, device=weight.device, dtype=torch.bool
        )
        off_mask[diagonal, diagonal] = False
        off_values = weight.permute(0, 1, 2)[off_mask]
        result.update(
            {
                "weight_rms": float(weight.square().mean().sqrt().item()),
                "weight_max_abs": float(weight.abs().max().item()),
                "diagonal_weight_rms": float(diagonal_values.square().mean().sqrt().item()),
                "off_diagonal_weight_rms": float(off_values.square().mean().sqrt().item()) if off_values.numel() else 0.0,
                "bias_rms": float(module.bias.detach().float().square().mean().sqrt().item())
                if module.bias is not None
                else 0.0,
                "bias_max_abs": float(module.bias.detach().float().abs().max().item())
                if module.bias is not None
                else 0.0,
                "kernel_size": list(module.kernel_size),
                "stride": list(module.stride),
            }
        )
    elif isinstance(module, nn.GroupNorm):
        result.update(
            {
                "num_groups": module.num_groups,
                "num_channels": module.num_channels,
                "eps": module.eps,
                "affine": module.affine,
            }
        )
    return result


def update_cascade_stats(
    cascade: nn.Sequential,
    values: Tensor,
    valid_mask: Tensor,
    quantizer,
    direction: str,
    stats: dict[str, ActivationStats],
    layers: list[dict[str, Any]],
) -> Tensor:
    x = values.transpose(1, 2).contiguous()
    input_mask = quantizer._resize_valid_mask(valid_mask, x.shape[-1])
    input_vectors = x.transpose(1, 2)[input_mask]
    previous_rms = (
        float(input_vectors.float().square().mean().sqrt().item())
        if input_vectors.numel()
        else 0.0
    )
    for index, module in enumerate(cascade):
        x = module(x)
        length = x.shape[-1]
        stage_mask = quantizer._resize_valid_mask(valid_mask, length)
        vectors = x.transpose(1, 2)[stage_mask]
        name = f"{direction}.{index:02d}.{type(module).__name__}"
        stats[name].add(vectors)
        current_rms = float(vectors.float().square().mean().sqrt().item()) if vectors.numel() else 0.0
        layer_info = parameter_stats(module)
        layer_info.update(
            {
                "name": name,
                "length": int(length),
                "input_rms": previous_rms,
                "output_rms": current_rms,
                "rms_gain": current_rms / max(previous_rms, 1e-12),
            }
        )
        layers.append(layer_info)
        previous_rms = current_rms
    return x.transpose(1, 2).contiguous()


def finalize_cascade_layers(
    layers: list[dict[str, Any]],
    stats: dict[str, ActivationStats],
    input_rms: float,
) -> list[dict[str, Any]]:
    """Return one report row per operation, with split-wide activation RMS."""
    unique: dict[str, dict[str, Any]] = {}
    for layer in layers:
        unique.setdefault(layer["name"], layer)

    result: list[dict[str, Any]] = []
    previous_rms = float(input_rms)
    for name in sorted(unique):
        layer = dict(unique[name])
        activation = stats[name].finalize()
        output_rms = float(activation.get("rms", 0.0))
        layer.update(
            {
                "input_rms": previous_rms,
                "output_rms": output_rms,
                "rms_gain": output_rms / max(previous_rms, 1e-12),
                "activation": activation,
            }
        )
        result.append(layer)
        previous_rms = output_rms
    return result


def codebook_snapshot(book, validation_counts: Tensor) -> dict[str, Any]:
    embedding = book.embedding.detach().float()
    ema_count = book.ema_count.detach().float()
    ema_sum = book.ema_sum.detach().float()
    norms = embedding.norm(dim=-1)
    count_quantiles = torch.quantile(
        ema_count,
        torch.tensor([0.0, 0.1, 0.5, 0.9, 0.99, 1.0], device=ema_count.device),
    )
    validation_prob = validation_counts.float() / validation_counts.sum().clamp_min(1)
    nonzero = validation_prob > 0
    perplexity = torch.exp(
        -(validation_prob[nonzero] * validation_prob[nonzero].log()).sum()
    ) if bool(nonzero.any()) else torch.tensor(0.0, device=embedding.device)
    restart_threshold = float(book.restart_threshold)
    return {
        "codebook_size": book.codebook_size,
        "embed_dim": int(embedding.shape[1]),
        "embedding": matrix_stats(embedding),
        "ema_sum_rms": float(ema_sum.square().mean().sqrt().item()),
        "ema_count_quantiles_p0_p10_p50_p90_p99_p100": [
            float(value.item()) for value in count_quantiles
        ],
        "ema_count_below_0_01": int((ema_count < 0.01).sum().item()),
        "ema_count_below_0_1": int((ema_count < 0.1).sum().item()),
        "ema_count_below_restart_threshold": int(
            (ema_count < restart_threshold).sum().item()
        ) if restart_threshold > 0 else None,
        "restart_threshold": restart_threshold,
        "validation_assignments": int(validation_counts.sum().item()),
        "validation_used": int((validation_counts > 0).sum().item()),
        "validation_perplexity": float(perplexity.item()),
        "validation_max_assignment_share": float(validation_prob.max().item())
        if validation_prob.numel() else 0.0,
        "validation_top10_counts": [
            int(value.item()) for value in validation_counts.topk(10).values
        ],
        "validation_zero_assignment_entries": int((validation_counts == 0).sum().item()),
    }


def analyze_checkpoint(args: argparse.Namespace, checkpoint_path: Path, label: str) -> dict[str, Any]:
    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")
    device = choose_device(args.device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = NCMTokenizerConfig.from_dict(checkpoint["config"])
    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise SystemExit(f"Missing dataset metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    pad_id = int(metadata["token_ids"]["[PAD]"])
    if (
        int(metadata["sequence_length"]) != config.context_length
        or int(metadata["vocab_size"]) != config.vocab_size
        or pad_id != config.pad_token_id
    ):
        raise SystemExit("Dataset metadata does not match checkpoint configuration.")

    model = NCMTokenizer(config).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    quantizer = model.quantizer
    if quantizer.learned_down_l1 is None or quantizer.learned_up_l1 is None:
        raise SystemExit(f"{checkpoint_path} does not contain a learned L1 sampler.")

    down_input_stats = ActivationStats(config.embed_dim)
    downsample_output_stats = ActivationStats(config.embed_dim)
    up_input_stats = ActivationStats(config.embed_dim)
    activation_stats: dict[str, ActivationStats] = {}
    for direction, cascade in (
        ("down", quantizer.learned_down_l1),
        ("up", quantizer.learned_up_l1),
    ):
        for index, _ in enumerate(cascade):
            name = f"{direction}.{index:02d}.{type(cascade[index]).__name__}"
            activation_stats[name] = ActivationStats(config.embed_dim)

    down_layers: list[dict[str, Any]] = []
    up_layers: list[dict[str, Any]] = []
    phi_stats = {
        "upsample_square_sum": 0.0,
        "conv_square_sum": 0.0,
        "phi_square_sum": 0.0,
        "upsample_conv_dot_sum": 0.0,
        "conv_plus_identity_square_sum": 0.0,
        "scalar_count": 0,
    }
    validation_counts = torch.zeros(
        quantizer.codebooks[0].codebook_size, dtype=torch.long, device=device
    )
    dataset = TokenChunkDataset(
        args.data_dir / f"{args.split}.bin", config.context_length
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    amp_enabled = (
        args.amp == "bf16"
        and device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )
    batches_seen = 0

    with torch.inference_mode():
        for input_ids in loader:
            if args.max_batches and batches_seen >= args.max_batches:
                break
            input_ids = input_ids.to(device, non_blocking=True)
            valid_mask = input_ids.ne(config.pad_token_id)
            padding_mask = ~valid_mask
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=amp_enabled,
            ):
                features = model.encoder(input_ids, padding_mask)
                down_input_stats.add(features[valid_mask])
                downsampled = update_cascade_stats(
                    quantizer.learned_down_l1,
                    features,
                    valid_mask,
                    quantizer,
                    "down",
                    activation_stats,
                    down_layers,
                )

            level_valid = quantizer._resize_valid_mask(valid_mask, config.levels[0])
            downsample_output_stats.add(downsampled[level_valid])
            flat = downsampled.reshape(-1, config.embed_dim).float()
            indices = quantizer.codebooks[0]._distances(flat).argmin(dim=-1)
            indices = indices.view(input_ids.shape[0], config.levels[0])
            validation_counts += torch.bincount(
                indices[level_valid], minlength=quantizer.codebooks[0].codebook_size
            )

            quantized = F.embedding(indices, quantizer.codebooks[0].embedding)
            quantized = quantized.masked_fill(~level_valid.unsqueeze(-1), 0.0)
            up_input_stats.add(quantized[level_valid])
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=amp_enabled,
            ):
                upsampled = update_cascade_stats(
                    quantizer.learned_up_l1,
                    quantized,
                    valid_mask,
                    quantizer,
                    "up",
                    activation_stats,
                    up_layers,
                )
                phi_conv = quantizer.quant_resi[0].conv(
                    upsampled.transpose(1, 2)
                ).transpose(1, 2)
                phi_output = (
                    upsampled * (1.0 - quantizer.quant_resi[0].ratio)
                    + phi_conv * quantizer.quant_resi[0].ratio
                )

            full_valid = valid_mask
            up_valid_vectors = upsampled[full_valid].float()
            conv_valid_vectors = phi_conv[full_valid].float()
            phi_valid_vectors = phi_output[full_valid].float()
            if up_valid_vectors.numel():
                up64 = up_valid_vectors.double()
                conv64 = conv_valid_vectors.double()
                phi64 = phi_valid_vectors.double()
                phi_stats["upsample_square_sum"] += float(up64.square().sum().item())
                phi_stats["conv_square_sum"] += float(conv64.square().sum().item())
                phi_stats["phi_square_sum"] += float(phi64.square().sum().item())
                phi_stats["upsample_conv_dot_sum"] += float((up64 * conv64).sum().item())
                phi_stats["conv_plus_identity_square_sum"] += float(
                    (conv64 + up64).square().sum().item()
                )
                phi_stats["scalar_count"] += int(up64.numel())
            batches_seen += 1

    book = quantizer.codebooks[0]
    result = {
        "label": label,
        "checkpoint": str(checkpoint_path),
        "global_step": int(checkpoint.get("global_step", -1)),
        "split": args.split,
        "sequences": min(len(dataset), batches_seen * args.batch_size),
        "batches": batches_seen,
        "device": str(device),
        "amp_bf16": amp_enabled,
        "config": {
            "context_length": config.context_length,
            "embed_dim": config.embed_dim,
            "levels": list(config.levels),
            "learned_l1_cascade": config.learned_l1_cascade,
            "learned_l1_cascade_base": config.learned_l1_cascade_base,
            "learned_l1_cascade_norm": config.learned_l1_cascade_norm,
            "learned_l1_cascade_norm_final": config.learned_l1_cascade_norm_final,
        },
        "encoder_features": down_input_stats.finalize(),
        "downsample_stages": finalize_cascade_layers(
            down_layers, activation_stats, down_input_stats.finalize()["rms"]
        ),
        "l1_downsample_output": downsample_output_stats.finalize(),
        "codebook": codebook_snapshot(book, validation_counts),
        "upsample_input": up_input_stats.finalize(),
        "upsample_stages": finalize_cascade_layers(
            up_layers, activation_stats, up_input_stats.finalize()["rms"]
        ),
        "residual_phi": {
            "ratio": quantizer.quant_resi[0].ratio,
            "conv_weight_rms": float(
                quantizer.quant_resi[0].conv.weight.detach().float().square().mean().sqrt().item()
            ),
            "conv_bias_rms": float(
                quantizer.quant_resi[0].conv.bias.detach().float().square().mean().sqrt().item()
            ),
            "upsample_rms": math.sqrt(
                phi_stats["upsample_square_sum"] / max(phi_stats["scalar_count"], 1)
            ),
            "conv_rms": math.sqrt(
                phi_stats["conv_square_sum"] / max(phi_stats["scalar_count"], 1)
            ),
            "phi_rms": math.sqrt(
                phi_stats["phi_square_sum"] / max(phi_stats["scalar_count"], 1)
            ),
            "cosine_upsample_conv": phi_stats["upsample_conv_dot_sum"]
            / max(
                math.sqrt(
                    phi_stats["upsample_square_sum"] * phi_stats["conv_square_sum"]
                ),
                1e-12,
            ),
            "relative_rms_conv_plus_identity": math.sqrt(
                phi_stats["conv_plus_identity_square_sum"]
                / max(phi_stats["upsample_square_sum"], 1e-12)
            ),
            "scalar_count": phi_stats["scalar_count"],
        },
    }
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--label", action="append", default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ncm-wikipedia-ru-128"))
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-batches", type=int, default=0, help="0 processes the complete split.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.max_batches < 0:
        parser.error("--batch-size must be positive and --max-batches non-negative")
    if args.label is not None and len(args.label) != len(args.checkpoint):
        parser.error("Pass exactly one --label for every --checkpoint")
    if args.label is None:
        args.label = [
            f"{path.parent.parent.name}-{path.stem}".replace("/", "-")
            for path in args.checkpoint
        ]
    if len(set(args.label)) != len(args.label):
        parser.error("Checkpoint labels must be unique")
    return args


def main() -> int:
    args = parse_args()
    results = []
    for checkpoint_path, label in zip(args.checkpoint, args.label):
        result = analyze_checkpoint(args, checkpoint_path, label)
        results.append(result)
        print(f"\n[{label}] checkpoint={checkpoint_path} step={result['global_step']}")
        print("Downsample cascade:")
        for stage in result["downsample_stages"]:
            activation = stage["activation"]
            print(
                f"  {stage['name']:<22s} len={stage['length']:>3d} "
                f"rms={activation.get('rms', 0.0):>10.5f} "
                f"p99|x|={activation.get('p99_abs_sampled', 0.0):>10.5f} "
                f"rank={activation.get('effective_rank_sampled', 0.0):>6.1f}/"
                f"{result['config']['embed_dim']} "
                f"gain={stage['rms_gain']:>9.4f} "
                f"W_rms={stage.get('weight_rms', 0.0):>9.5f}"
            )
        codebook = result["codebook"]
        ema_quantiles = codebook["ema_count_quantiles_p0_p10_p50_p90_p99_p100"]
        down_output = result["l1_downsample_output"]
        print(
            "L1 downsample output: "
            f"rms={down_output.get('rms', 0.0):.6f} "
            f"rank={down_output.get('effective_rank_sampled', 0.0):.2f}/"
            f"{result['config']['embed_dim']} "
            f"rank_samples={down_output.get('rank_sample_vectors', 0)}"
        )
        print(
            "L1 codebook: "
            f"used={codebook['validation_used']}/{codebook['codebook_size']} "
            f"ppl={codebook['validation_perplexity']:.2f} "
            f"rank={codebook['embedding']['effective_rank']:.2f}/"
            f"{codebook['embed_dim']} "
            f"centered_rms={codebook['embedding']['centered_rms']:.5f} "
            f"norm_p50={codebook['embedding']['norm_p50']:.5f} "
            f"norm_max={codebook['embedding']['norm_max']:.5f} "
            f"zero_norm={codebook['embedding']['near_zero_norm_lt_1e-6']}"
        )
        print(
            "EMA: "
            f"count[p0,p10,p50,p90,p99,max]="
            f"{[round(value, 5) for value in ema_quantiles]} "
            f"count_lt_0.1={codebook['ema_count_below_0_1']} "
            f"sum_rms={codebook['ema_sum_rms']:.6f}"
        )
        print("Upsample cascade:")
        for stage in result["upsample_stages"]:
            activation = stage["activation"]
            print(
                f"  {stage['name']:<22s} len={stage['length']:>3d} "
                f"rms={activation.get('rms', 0.0):>10.5f} "
                f"p99|x|={activation.get('p99_abs_sampled', 0.0):>10.5f} "
                f"gain={stage['rms_gain']:>9.4f} "
                f"W_rms={stage.get('weight_rms', 0.0):>9.5f}"
            )
        phi = result["residual_phi"]
        print(
            "ResidualPhi: "
            f"up_rms={phi['upsample_rms_sum']:.6f} "
            f"conv_rms={phi['conv_rms_sum']:.6f} "
            f"out_rms={phi['phi_rms_sum']:.6f} "
            f"cos(up,conv)={phi['cosine_sum']:.6f} "
            f"rel(conv+up)={phi['relative_conv_plus_identity_sum']:.6f}"
        )

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for result in results:
            path = args.output_dir / f"{result['label']}-l1-cascade.json"
            path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"Saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
