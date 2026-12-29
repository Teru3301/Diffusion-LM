import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from cdlm.encoder import EncoderConfig, ResidualNCMEncoder


def stats(name, x):
    x = x.detach().float()
    print(
        f"{name:28s}"
        f" shape={tuple(x.shape)!s:20s}"
        f" mean={x.mean().item(): .5f}"
        f" std={x.std().item(): .5f}"
        f" rms={x.square().mean().sqrt().item(): .5f}"
        f" min={x.min().item(): .5f}"
        f" max={x.max().item(): .5f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="runs/encoder-wikipedia-ru-queryfix-phase2/checkpoints/best.pt",
    )
    parser.add_argument("--data-dir", default="data/encoder-wikipedia-ru")
    parser.add_argument("--split", choices=["train", "validation"], default="train")
    parser.add_argument("--rows", type=int, nargs="+", default=[27677, 5628, 41279, 48807])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = EncoderConfig(**checkpoint["config"])
    model = ResidualNCMEncoder(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    import json
    import numpy as np

    metadata_path = Path(args.data_dir) / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    data_path = Path(args.data_dir) / f"{args.split}.bin"
    seq_len = int(metadata["sequence_length"])
    num_rows = int(metadata[f"{args.split}_chunks"])
    expected_bytes = num_rows * seq_len * np.dtype(np.int32).itemsize

    if data_path.stat().st_size != expected_bytes:
        raise RuntimeError(
            f"{data_path} size mismatch: "
            f"expected {expected_bytes}, got {data_path.stat().st_size}"
        )

    data = np.memmap(
        data_path,
        mode="r",
        dtype=np.int32,
        shape=(num_rows, seq_len),
    )

    print(f"checkpoint step={checkpoint.get('global_step')}")
    print(f"device={device}")
    print(f"split={args.split}")
    print(f"data shape={data.shape}")

    selected = []
    for row in args.rows:
        if row < 0 or row >= num_rows:
            print(f"Skipping invalid row {row}; available rows: 0..{num_rows - 1}")
            continue
        tokens = torch.from_numpy(data[row].copy()).long()
        selected.append((row, tokens))

    if len(selected) < 2:
        raise RuntimeError("Need at least two valid rows for comparison")

    all_levels = []
    all_latents = []

    with torch.inference_mode():
        for row, tokens in selected:
            x = tokens.unsqueeze(0).to(device)
            output = model(x)

            print(f"\n{'=' * 20} ROW {row} {'=' * 20}")

            # Эти поля соответствуют текущему интерфейсу прототипа.
            stats("initial_features", output.initial_features)
            stats("final_residual", output.final_residual)

            residual = output.initial_features

            row_levels = []
            row_latents = []

            for i, (delta, latent, cumulative) in enumerate(
                zip(
                    output.contributions,
                    output.latents,
                    output.cumulative_representations,
                )
            ):
                residual_before = residual
                residual_after = residual_before - delta

                cos = F.cosine_similarity(
                    residual_before.float().flatten(1),
                    delta.float().flatten(1),
                    dim=1,
                ).mean()

                ratio = (
                    delta.float().square().mean().sqrt()
                    / (residual_before.float().square().mean().sqrt() + 1e-8)
                )

                print(f"\nLEVEL {i + 1}")
                stats("residual_before", residual_before)
                stats("latent", latent)
                stats("delta", delta)
                stats("residual_after", residual_after)
                stats("cumulative", cumulative)
                print(f"cos(residual, delta)        {cos.item(): .5f}")
                print(f"delta/residual RMS ratio    {ratio.item(): .5f}")

                residual = residual_after
                row_levels.append(cumulative.detach().float().cpu())
                row_latents.append(latent.detach().float().cpu())

            all_levels.append(row_levels)
            all_latents.append(row_latents)

    print(f"\n{'=' * 24} CROSS-EXAMPLE COMPARISON {'=' * 24}")
    for level_idx in range(len(all_levels[0])):
        zs = torch.cat(
            [levels[level_idx].mean(dim=1) for levels in all_levels],
            dim=0,
        )
        latents = torch.cat(
            [levels[level_idx].mean(dim=1) for levels in all_latents],
            dim=0,
        )

        z_norm = zs.norm(dim=-1).mean().item()
        z_std = zs.std(dim=0).mean().item()
        latent_std = latents.std(dim=0).mean().item()

        pairwise = F.normalize(zs, dim=-1) @ F.normalize(zs, dim=-1).T
        mask = ~torch.eye(pairwise.size(0), dtype=torch.bool)
        mean_similarity = pairwise[mask].mean().item()

        print(f"\nLEVEL {level_idx + 1}")
        print(f"mean pooled Z norm:             {z_norm:.5f}")
        print(f"mean feature std across rows:   {z_std:.5f}")
        print(f"mean latent feature std:        {latent_std:.5f}")
        print(f"mean pairwise cosine of Z:      {mean_similarity:.5f}")


if __name__ == "__main__":
    main()
