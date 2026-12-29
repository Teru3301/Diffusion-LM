"""Multiscale residual vector quantization used by the NCM tokenizer."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
import torch.distributed as dist


@dataclass
class ResidualQuantizerOutput:
    z_q: Tensor
    z_hat: Tensor
    indices: Tensor
    level_indices: tuple[Tensor, ...]
    prefixes: tuple[Tensor, ...]
    commitment_loss: Tensor
    perplexities: tuple[Tensor, ...]
    selected_levels: int


class EMAVectorQuantizer(nn.Module):
    """Non-gradient codebook with EMA updates and safe dead-code replacement."""

    def __init__(
        self,
        codebook_size: int,
        embed_dim: int,
        decay: float,
        epsilon: float,
        restart_threshold: float,
    ) -> None:
        super().__init__()
        # The released NCM tokenizer initializes EMA codebooks from a standard
        # normal distribution and seeds EMA sums/counts consistently.
        initial = torch.randn(codebook_size, embed_dim)
        self.register_buffer("embedding", initial)
        self.register_buffer("ema_count", torch.ones(codebook_size))
        self.register_buffer("ema_sum", initial.clone())
        self.decay = float(decay)
        self.epsilon = float(epsilon)
        self.restart_threshold = float(restart_threshold)

    @property
    def codebook_size(self) -> int:
        return int(self.embedding.shape[0])

    def _distances(self, vectors: Tensor) -> Tensor:
        vectors = vectors.float()
        codebook = self.embedding.float()
        return (
            vectors.square().sum(dim=1, keepdim=True)
            + codebook.square().sum(dim=1).unsqueeze(0)
            - 2.0 * vectors @ codebook.t()
        )

    @torch.no_grad()
    def _update_ema(self, vectors: Tensor, indices: Tensor) -> None:
        vectors = vectors.detach().float()
        flat_indices = indices.reshape(-1)
        counts = torch.bincount(flat_indices, minlength=self.codebook_size).float()
        sums = torch.zeros_like(self.ema_sum)
        sums.index_add_(0, flat_indices, vectors)

        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            dist.all_reduce(sums, op=dist.ReduceOp.SUM)

        self.ema_count.mul_(self.decay).add_(counts, alpha=1.0 - self.decay)
        self.ema_sum.mul_(self.decay).add_(sums, alpha=1.0 - self.decay)

        total = self.ema_count.sum()
        smoothed = (
            (self.ema_count + self.epsilon)
            / (total + self.codebook_size * self.epsilon)
            * total
        )
        updated = self.ema_sum / smoothed.clamp_min(self.epsilon).unsqueeze(1)
        self.embedding.copy_(updated)

        # Restart rarely used entries from current residual vectors. Keep EMA
        # count and sum mutually consistent (count=1, sum=vector); otherwise
        # the restarted entry can immediately acquire an abnormally large norm.
        if self.restart_threshold > 0.0 and vectors.shape[0] > 0:
            dead = self.ema_count < self.restart_threshold
            number_dead = int(dead.sum().item())
            if number_dead:
                sample_ids = torch.randint(
                    0, vectors.shape[0], (number_dead,), device=vectors.device
                )
                replacement = vectors[sample_ids]
                self.embedding[dead] = replacement
                self.ema_count[dead] = 1.0
                self.ema_sum[dead] = replacement

    def forward(self, vectors: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Quantize [B, L, D] vectors and optionally update EMA codebook."""
        if vectors.ndim != 3 or vectors.shape[-1] != self.embedding.shape[-1]:
            raise ValueError("vectors must have shape [batch, length, embed_dim]")
        batch, length, width = vectors.shape
        flat = vectors.detach().float().reshape(-1, width)
        distances = self._distances(flat)
        indices = distances.argmin(dim=-1).view(batch, length)

        if self.training:
            self._update_ema(flat, indices)

        quantized = F.embedding(indices, self.embedding).to(vectors.dtype)
        counts = torch.bincount(indices.reshape(-1), minlength=self.codebook_size).float()
        probabilities = counts / counts.sum().clamp_min(1.0)
        nonzero = probabilities > 0
        perplexity = torch.exp(
            -(probabilities[nonzero] * probabilities[nonzero].log()).sum()
        )
        return quantized, indices, perplexity


class ResidualPhi(nn.Module):
    """Per-level residual convolution blended with the identity mapping."""

    def __init__(self, embed_dim: int, ratio: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1)
        self.ratio = float(ratio)

    def forward(self, x: Tensor) -> Tensor:
        if self.ratio == 0.0:
            return x
        convolved = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return x * (1.0 - self.ratio) + convolved * self.ratio


class MultiscaleResidualVectorQuantizer(nn.Module):
    """Residual VQ over a coarse-to-fine sequence-length hierarchy.

    At each level, the current residual is area-resized, quantized using that
    level's codebook, linearly upsampled to the full context length, and added
    to the cumulative reconstruction. The contribution is subtracted before
    the next level. This follows the official NCM tokenizer's core algorithm.
    """

    def __init__(
        self,
        levels: tuple[int, ...],
        codebook_sizes: tuple[int, ...],
        embed_dim: int,
        commitment_cost: float = 0.25,
        ema_decay: float = 0.99,
        ema_epsilon: float = 1e-5,
        restart_threshold: float = 0.05,
        quant_resi_ratio: float = 0.5,
        fine_drop_prob: float = 0.5,
        fine_drop_min_keep: int = 1,
    ) -> None:
        super().__init__()
        if len(levels) != len(codebook_sizes):
            raise ValueError("levels and codebook_sizes must have equal length")
        if any(a >= b for a, b in zip(levels, levels[1:])):
            raise ValueError("levels must be strictly increasing")
        self.levels = tuple(int(value) for value in levels)
        self.embed_dim = int(embed_dim)
        self.commitment_cost = float(commitment_cost)
        self.fine_drop_prob = float(fine_drop_prob)
        self.fine_drop_min_keep = int(fine_drop_min_keep)
        self.codebooks = nn.ModuleList(
            EMAVectorQuantizer(size, embed_dim, ema_decay, ema_epsilon, restart_threshold)
            for size in codebook_sizes
        )
        self.quant_resi = nn.ModuleList(
            ResidualPhi(embed_dim, quant_resi_ratio) for _ in levels
        )

    @property
    def context_length(self) -> int:
        return self.levels[-1]

    @property
    def total_codes(self) -> int:
        return sum(self.levels)

    def _downsample(self, x: Tensor, target_length: int) -> Tensor:
        if x.shape[1] == target_length:
            return x
        return F.interpolate(
            x.transpose(1, 2), size=target_length, mode="area"
        ).transpose(1, 2).contiguous()

    def _upsample(self, x: Tensor) -> Tensor:
        if x.shape[1] == self.context_length:
            return x
        return F.interpolate(
            x.transpose(1, 2),
            size=self.context_length,
            mode="linear",
            align_corners=False,
        ).transpose(1, 2).contiguous()

    def _level_contribution(self, code_vectors: Tensor, level_index: int) -> Tensor:
        return self.quant_resi[level_index](self._upsample(code_vectors))

    def forward(self, z: Tensor) -> ResidualQuantizerOutput:
        if z.ndim != 3:
            raise ValueError("z must have shape [batch, context_length, embed_dim]")
        if z.shape[1] != self.context_length or z.shape[2] != self.embed_dim:
            raise ValueError(
                f"expected [batch, {self.context_length}, {self.embed_dim}], "
                f"got {tuple(z.shape)}"
            )

        target = z.float()
        residual = target.detach().clone()
        cumulative = torch.zeros_like(target)
        level_indices: list[Tensor] = []
        prefixes: list[Tensor] = []
        perplexities: list[Tensor] = []
        loss = target.new_zeros(())

        for level_index, level_length in enumerate(self.levels):
            level_input = self._downsample(residual, level_length)
            quantized_level, indices, perplexity = self.codebooks[level_index](
                level_input
            )
            contribution = self._level_contribution(quantized_level, level_index)
            cumulative = cumulative + contribution
            residual = residual - contribution.detach()

            # Match the NCM tokenizer objective: every cumulative prefix is
            # encouraged to approximate the same pre-quantization features.
            loss = loss + self.commitment_cost * F.mse_loss(
                cumulative.detach(), target
            )
            loss = loss + F.mse_loss(cumulative, target.detach())

            level_indices.append(indices)
            prefixes.append(cumulative)
            perplexities.append(perplexity)

        loss = loss / len(self.levels)
        selected_levels = len(self.levels)
        if (
            self.training
            and self.fine_drop_prob > 0.0
            and len(self.levels) > self.fine_drop_min_keep
            and torch.rand((), device=z.device).item() < self.fine_drop_prob
        ):
            selected_levels = int(
                torch.randint(
                    self.fine_drop_min_keep,
                    len(self.levels),
                    (),
                    device=z.device,
                ).item()
            )

        chosen = prefixes[selected_levels - 1].to(z.dtype)
        z_q = z + (chosen - z).detach()
        indices_packed = torch.cat(level_indices, dim=1)
        return ResidualQuantizerOutput(
            z_q=z_q,
            z_hat=prefixes[-1],
            indices=indices_packed,
            level_indices=tuple(level_indices),
            prefixes=tuple(prefixes),
            commitment_loss=loss,
            perplexities=tuple(perplexities),
            selected_levels=selected_levels,
        )

    @torch.no_grad()
    def decode_prefixes(self, indices: Tensor) -> tuple[Tensor, ...]:
        """Reconstruct latent sequences for every prefix from packed codes."""
        if indices.ndim != 2:
            raise ValueError("indices must have shape [batch, total_codes]")
        if indices.shape[1] != self.total_codes:
            raise ValueError(
                f"expected {self.total_codes} packed codes, got {indices.shape[1]}"
            )
        cumulative = torch.zeros(
            indices.shape[0],
            self.context_length,
            self.embed_dim,
            device=indices.device,
            dtype=self.codebooks[0].embedding.dtype,
        )
        outputs: list[Tensor] = []
        offset = 0
        for level_index, level_length in enumerate(self.levels):
            level_ids = indices[:, offset : offset + level_length]
            if torch.any(level_ids < 0) or torch.any(
                level_ids >= self.codebooks[level_index].codebook_size
            ):
                raise ValueError(f"code index out of range at level {level_index}")
            quantized = F.embedding(
                level_ids, self.codebooks[level_index].embedding
            )
            contribution = self._level_contribution(quantized, level_index)
            cumulative = cumulative + contribution
            outputs.append(cumulative.clone())
            offset += level_length
        return tuple(outputs)

    @torch.no_grad()
    def decode(self, indices: Tensor, num_levels: int | None = None) -> Tensor:
        """Decode packed discrete codes into one cumulative latent sequence."""
        prefixes = self.decode_prefixes(indices)
        if num_levels is None:
            num_levels = len(prefixes)
        if not 1 <= num_levels <= len(prefixes):
            raise ValueError("num_levels is outside the available hierarchy")
        return prefixes[num_levels - 1]
