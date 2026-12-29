#!/usr/bin/env python3
"""CPU/GPU smoke check for the encoder-only CDLM prototype."""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdlm.encoder import EncoderConfig, ResidualNCMEncoder, diagnostic_reconstruction_loss


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=48)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    config = EncoderConfig()
    model = ResidualNCMEncoder(config).to(device)
    input_ids = torch.randint(
        low=1,
        high=config.vocab_size,
        size=(args.batch_size, args.sequence_length),
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)

    output = model(input_ids, attention_mask)
    losses = diagnostic_reconstruction_loss(output, input_ids, attention_mask)
    losses.total.backward()

    print(f"device: {device}")
    print(f"latent budget: {output.total_latent_budget} vectors")
    print(f"latent shapes: {[tuple(x.shape) for x in output.latents]}")
    print(f"diagnostic CE per prefix: {[round(x.item(), 4) for x in losses.per_level]}")
    print(f"gradient smoke check: {'OK' if model.levels[0].latent_queries.grad is not None else 'FAILED'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
