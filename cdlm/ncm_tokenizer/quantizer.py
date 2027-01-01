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
    z_hat_st: Tensor
    residual_inputs: tuple[Tensor, ...]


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
        # Match the upstream NCM initialization: standard-normal codebooks
        # with EMA counts seeded at one and sums seeded from the embeddings.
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

    @torch.no_grad()
    def initialize_from_kmeans(
        self, vectors: Tensor, iterations: int = 10
    ) -> None:
        """Initialize embeddings and EMA statistics from representative vectors.

        A data-dependent initialization avoids starting every scale with
        unit-normal vectors when the residual distribution has a very
        different magnitude or geometry.
        """
        if vectors.ndim != 2 or vectors.shape[1] != self.embedding.shape[1]:
            raise ValueError(
                "vectors must have shape [num_vectors, embed_dim]"
            )
        if iterations <= 0:
            raise ValueError("iterations must be positive")
        if vectors.shape[0] < self.codebook_size:
            raise ValueError(
                f"k-means needs at least {self.codebook_size} vectors; "
                f"got {vectors.shape[0]}"
            )
        samples = vectors.detach().to(
            device=self.embedding.device, dtype=torch.float32
        )
        if not torch.isfinite(samples).all():
            raise ValueError("k-means vectors must be finite")

        # k-means++ seeding spreads initial centers across the observed
        # residual distribution instead of allowing random duplicates from
        # one dense region to leave other clusters unrepresented.
        centers = torch.empty(
            self.codebook_size,
            samples.shape[1],
            device=samples.device,
            dtype=samples.dtype,
        )
        chosen = torch.zeros(
            samples.shape[0], device=samples.device, dtype=torch.bool
        )
        first = torch.randint(samples.shape[0], (), device=samples.device)
        centers[0] = samples[first]
        chosen[first] = True
        closest_distances = (samples - centers[0]).square().sum(dim=1)
        for center_index in range(1, self.codebook_size):
            weights = closest_distances.masked_fill(chosen, 0.0)
            weight_sum = weights.sum()
            if torch.isfinite(weight_sum) and weight_sum > 0:
                next_index = torch.multinomial(weights, 1).squeeze(0)
            else:
                available = (~chosen).nonzero(as_tuple=False).flatten()
                next_index = available[
                    torch.randint(available.numel(), (), device=samples.device)
                ]
            centers[center_index] = samples[next_index]
            chosen[next_index] = True
            new_distances = (
                samples - centers[center_index]
            ).square().sum(dim=1)
            closest_distances = torch.minimum(
                closest_distances, new_distances
            )

        for _ in range(iterations):
            distances = (
                samples.square().sum(dim=1, keepdim=True)
                + centers.square().sum(dim=1).unsqueeze(0)
                - 2.0 * samples @ centers.t()
            )
            assignments = distances.argmin(dim=1)
            counts = torch.bincount(
                assignments, minlength=self.codebook_size
            ).to(samples.dtype)
            sums = torch.zeros_like(centers)
            sums.index_add_(0, assignments, samples)

            nonempty = counts > 0
            updated = centers.clone()
            updated[nonempty] = sums[nonempty] / counts[nonempty].unsqueeze(1)
            empty = (~nonempty).nonzero(as_tuple=False).flatten()
            if empty.numel():
                nearest_distance = distances.min(dim=1).values
                replacement_ids = nearest_distance.topk(
                    min(empty.numel(), samples.shape[0])
                ).indices
                if replacement_ids.numel() < empty.numel():
                    extra = torch.randint(
                        samples.shape[0],
                        (empty.numel() - replacement_ids.numel(),),
                        device=samples.device,
                    )
                    replacement_ids = torch.cat((replacement_ids, extra))
                updated[empty] = samples[replacement_ids]
            centers = updated

        self.embedding.copy_(centers.to(self.embedding.dtype))
        self.ema_count.fill_(1.0)
        self.ema_sum.copy_(centers.to(self.ema_sum.dtype))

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

    def forward(
        self, vectors: Tensor, valid_mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Quantize [B, L, D] vectors and update EMA using valid positions only."""
        if vectors.ndim != 3 or vectors.shape[-1] != self.embedding.shape[-1]:
            raise ValueError("vectors must have shape [batch, length, embed_dim]")
        batch, length, width = vectors.shape
        flat = vectors.detach().float().reshape(-1, width)
        distances = self._distances(flat)
        indices = distances.argmin(dim=-1).view(batch, length)

        if valid_mask is None:
            valid_flat = torch.ones(batch * length, device=vectors.device, dtype=torch.bool)
        else:
            if valid_mask.shape != (batch, length):
                raise ValueError("valid_mask must have shape [batch, length]")
            valid_flat = valid_mask.to(device=vectors.device, dtype=torch.bool).reshape(-1)

        valid_indices = indices.reshape(-1)[valid_flat]
        if self.training and valid_indices.numel() > 0:
            self._update_ema(flat[valid_flat], valid_indices)

        quantized = F.embedding(indices, self.embedding).to(vectors.dtype)
        counts = torch.bincount(valid_indices, minlength=self.codebook_size).float()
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


def _plan_l1_cascade_strides(total_stride: int, base: int) -> list[int]:
    """Factor a first-level stride into small, exact down/up sampling stages."""
    if total_stride <= 0:
        raise ValueError("total_stride must be positive")
    if base < 2:
        raise ValueError("learned_l1_cascade_base must be at least 2")
    remaining = int(total_stride)
    strides: list[int] = []
    while remaining > 1:
        factor = min(base, remaining)
        while factor > 1 and remaining % factor:
            factor -= 1
        if factor <= 1:
            strides.append(remaining)
            remaining = 1
        else:
            strides.append(factor)
            remaining //= factor
    return strides or [1]


def _make_l1_cascade_norm(embed_dim: int) -> nn.GroupNorm:
    """Match upstream NCM cascade normalization (8 groups, no affine params)."""
    if embed_dim % 8 != 0 or embed_dim // 8 < 2:
        raise ValueError(
            "L1 cascade GroupNorm requires embed_dim divisible by 8 and at least 16"
        )
    return nn.GroupNorm(8, embed_dim, affine=False)


def _make_learned_l1_downsample(
    embed_dim: int,
    strides: list[int],
    *,
    inter_norm: bool = False,
    final_norm: bool = False,
) -> nn.Sequential:
    """Build the upstream NCM learned downsampling cascade.

    When enabled, GroupNorm is inserted before every Conv1d stage after the
    first; an optional final GroupNorm normalizes the one-vector output before
    it is passed to the L1 codebook.
    """
    layers: list[nn.Module] = []
    for stage_index, stride in enumerate(strides):
        if inter_norm and stage_index > 0:
            layers.append(_make_l1_cascade_norm(embed_dim))
        layer = nn.Conv1d(
            embed_dim, embed_dim, kernel_size=stride, stride=stride, bias=True
        )
        with torch.no_grad():
            layer.weight.zero_()
            channels = torch.arange(embed_dim)
            layer.weight[channels, channels, :] = 1.0 / stride
            layer.bias.zero_()
        layers.append(layer)
    if final_norm:
        layers.append(_make_l1_cascade_norm(embed_dim))
    return nn.Sequential(*layers)


def _make_learned_l1_upsample(
    embed_dim: int,
    strides: list[int],
    *,
    inter_norm: bool = False,
) -> nn.Sequential:
    """Build the upstream NCM repeat-expansion cascade with optional GroupNorm."""
    layers: list[nn.Module] = []
    for stage_index, stride in enumerate(reversed(strides)):
        if inter_norm and stage_index > 0:
            layers.append(_make_l1_cascade_norm(embed_dim))
        layer = nn.ConvTranspose1d(
            embed_dim, embed_dim, kernel_size=stride, stride=stride, bias=True
        )
        with torch.no_grad():
            layer.weight.zero_()
            channels = torch.arange(embed_dim)
            layer.weight[channels, channels, :] = 1.0
            layer.bias.zero_()
        layers.append(layer)
    return nn.Sequential(*layers)


class MultiscaleResidualVectorQuantizer(nn.Module):
    """Residual VQ over a coarse-to-fine sequence-length hierarchy.

    At each level, the current residual is resized, quantized using that
    level's codebook, transformed back to the full context length, and added
    to the cumulative reconstruction. The contribution is subtracted before
    the next level. Optionally, L1 uses the official NCM learned down/up
    sampling cascade instead of fixed area/linear interpolation.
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
        learned_l1_sampling: bool = False,
        learned_l1_cascade: bool = False,
        learned_l1_cascade_base: int = 4,
        learned_l1_cascade_norm: bool = False,
        learned_l1_cascade_norm_final: bool = False,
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
        self.learned_l1_sampling = bool(learned_l1_sampling)
        self.learned_l1_cascade = bool(learned_l1_cascade)
        self.learned_l1_cascade_base = int(learned_l1_cascade_base)
        self.learned_l1_cascade_norm = bool(learned_l1_cascade_norm)
        self.learned_l1_cascade_norm_final = bool(learned_l1_cascade_norm_final)
        if self.learned_l1_cascade_base < 2:
            raise ValueError("learned_l1_cascade_base must be at least 2")
        if self.learned_l1_sampling:
            first_level = self.levels[0]
            if self.context_length % first_level:
                raise ValueError(
                    "learned L1 sampling requires context_length to be "
                    "divisible by the first level length"
                )
            total_stride = self.context_length // first_level
            strides = (
                _plan_l1_cascade_strides(
                    total_stride, self.learned_l1_cascade_base
                )
                if self.learned_l1_cascade
                else [total_stride]
            )
            # Match the original NCM option semantics: normalization is only
            # inserted when the multi-stage cascade is enabled.
            inter_norm = self.learned_l1_cascade and self.learned_l1_cascade_norm
            final_norm = (
                self.learned_l1_cascade and self.learned_l1_cascade_norm_final
            )
            self.learned_down_l1 = _make_learned_l1_downsample(
                self.embed_dim,
                strides,
                inter_norm=inter_norm,
                final_norm=final_norm,
            )
            self.learned_up_l1 = _make_learned_l1_upsample(
                self.embed_dim, strides, inter_norm=inter_norm
            )
        else:
            self.learned_down_l1 = None
            self.learned_up_l1 = None
        self.codebooks = nn.ModuleList(
            EMAVectorQuantizer(
                size, embed_dim, ema_decay, ema_epsilon, restart_threshold
            )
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
        # The official NCM tokenizer replaces fixed area pooling only for L1.
        # Infer L1 by its unique target length so calibration and diagnostics
        # that call this helper directly use the same path as training.
        if (
            self.learned_down_l1 is not None
            and target_length == self.levels[0]
        ):
            downsampled = self.learned_down_l1(x.transpose(1, 2)).transpose(1, 2)
            if downsampled.shape[1] != target_length:
                raise RuntimeError(
                    "learned L1 downsampler produced an unexpected sequence length"
                )
            return downsampled.contiguous()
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

    def _resize_valid_mask(self, valid_mask: Tensor, target_length: int) -> Tensor:
        if valid_mask.shape[1] == target_length:
            return valid_mask
        valid_fraction = F.interpolate(
            valid_mask.float().unsqueeze(1), size=target_length, mode="area"
        ).squeeze(1)
        return valid_fraction > 0

    def _level_contribution(
        self,
        code_vectors: Tensor,
        level_index: int,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        if level_index == 0 and self.learned_up_l1 is not None:
            upsampled = self.learned_up_l1(
                code_vectors.transpose(1, 2)
            ).transpose(1, 2).contiguous()
            if upsampled.shape[1] != self.context_length:
                raise RuntimeError(
                    "learned L1 upsampler produced an unexpected sequence length"
                )
        else:
            upsampled = self._upsample(code_vectors)
        contribution = self.quant_resi[level_index](upsampled)
        if valid_mask is not None:
            contribution = contribution.masked_fill(
                ~valid_mask.unsqueeze(-1), 0.0
            )
        return contribution

    def forward(
        self,
        z: Tensor,
        valid_mask: Tensor | None = None,
        selected_levels: int | None = None,
        collect_residuals: bool = False,
    ) -> ResidualQuantizerOutput:
        """Quantize all levels and optionally select a prefix for text decoding.

        EMA updates and commitment loss cover every level. The optional prefix
        controls only which cumulative latent is sent to the text decoder.
        When omitted, the legacy fine-level dropout policy is used in training.
        """
        if z.ndim != 3:
            raise ValueError("z must have shape [batch, context_length, embed_dim]")
        if z.shape[1] != self.context_length or z.shape[2] != self.embed_dim:
            raise ValueError(
                f"expected [batch, {self.context_length}, {self.embed_dim}], "
                f"got {tuple(z.shape)}"
            )
        if selected_levels is not None:
            selected_levels = int(selected_levels)
            if not 1 <= selected_levels <= len(self.levels):
                raise ValueError(
                    f"selected_levels must be in [1, {len(self.levels)}]"
                )

        if valid_mask is None:
            valid_mask = torch.ones(z.shape[:2], device=z.device, dtype=torch.bool)
        elif valid_mask.shape != z.shape[:2]:
            raise ValueError("valid_mask must have shape [batch, context_length]")
        else:
            valid_mask = valid_mask.to(device=z.device, dtype=torch.bool)

        target = z.float()
        residual = target.detach().clone()
        # Optional differentiable surrogate follows the same forward residual
        # values while retaining gradients through the encoder and previous
        # level contributions for residual-distribution regularization.
        residual_for_loss = target if collect_residuals else None
        cumulative = torch.zeros_like(target)
        loss_mask = valid_mask.unsqueeze(-1).to(target.dtype)
        loss_denominator = (loss_mask.sum() * self.embed_dim).clamp_min(1.0)
        level_indices: list[Tensor] = []
        prefixes: list[Tensor] = []
        perplexities: list[Tensor] = []
        residual_inputs: list[Tensor] = []
        loss = target.new_zeros(())

        for level_index, level_length in enumerate(self.levels):
            level_input = self._downsample(residual, level_length)
            if collect_residuals:
                if residual_for_loss is None:
                    raise RuntimeError("residual loss path was not initialized")
                # This path has the same forward values as level_input, but
                # keeps gradients through the encoder and earlier cumulative
                # contributions. It is used only by the optional auxiliary loss.
                residual_inputs.append(
                    self._downsample(residual_for_loss, level_length)
                )
            level_valid = self._resize_valid_mask(valid_mask, level_length)
            quantized_level, indices, perplexity = self.codebooks[level_index](
                level_input, valid_mask=level_valid
            )
            # Match the upstream L1 straight-through path: gradients from
            # the VQ reconstruction objective train the learned downsampler,
            # while the forward value remains the nearest codebook vector.
            if level_index == 0 and self.learned_l1_sampling:
                quantized_level = level_input + (
                    quantized_level - level_input
                ).detach()
            quantized_level = quantized_level.masked_fill(
                ~level_valid.unsqueeze(-1), 0.0
            )
            contribution = self._level_contribution(
                quantized_level, level_index, valid_mask=valid_mask
            )
            cumulative = cumulative + contribution
            residual = residual - contribution.detach()
            if residual_for_loss is not None:
                residual_for_loss = residual_for_loss - contribution

            # Every cumulative prefix is trained against the same target, but
            # padded positions do not contribute to the commitment objective.
            prefix_error = (
                (cumulative.detach() - target).square() * loss_mask
            ).sum() / loss_denominator
            quantized_error = (
                (cumulative - target.detach()).square() * loss_mask
            ).sum() / loss_denominator
            loss = loss + self.commitment_cost * prefix_error + quantized_error

            level_indices.append(indices)
            prefixes.append(cumulative)
            perplexities.append(perplexity)

        loss = loss / len(self.levels)
        if selected_levels is None:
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
        z_hat = prefixes[-1]
        # Forward value is the exact quantized cumulative output. Backward
        # gradients reach both the encoder input and trainable residual
        # contribution transforms.
        z_hat_st = z_hat.to(z.dtype) + (z - z.detach())
        indices_packed = torch.cat(level_indices, dim=1)
        return ResidualQuantizerOutput(
            z_q=z_q,
            z_hat=z_hat,
            indices=indices_packed,
            level_indices=tuple(level_indices),
            prefixes=tuple(prefixes),
            commitment_loss=loss,
            perplexities=tuple(perplexities),
            selected_levels=selected_levels,
            z_hat_st=z_hat_st,
            residual_inputs=tuple(residual_inputs),
        )

    @torch.no_grad()
    def decode_prefixes(
        self, indices: Tensor, valid_mask: Tensor | None = None
    ) -> tuple[Tensor, ...]:
        """Reconstruct latent sequences for every prefix from packed codes."""
        if indices.ndim != 2:
            raise ValueError("indices must have shape [batch, total_codes]")
        if indices.shape[1] != self.total_codes:
            raise ValueError(
                f"expected {self.total_codes} packed codes, got {indices.shape[1]}"
            )
        if valid_mask is None:
            valid_mask = torch.ones(
                indices.shape[0], self.context_length,
                device=indices.device, dtype=torch.bool,
            )
        elif valid_mask.shape != (indices.shape[0], self.context_length):
            raise ValueError("valid_mask must have shape [batch, context_length]")
        else:
            valid_mask = valid_mask.to(device=indices.device, dtype=torch.bool)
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
            level_valid = self._resize_valid_mask(valid_mask, level_length)
            quantized = F.embedding(
                level_ids, self.codebooks[level_index].embedding
            ).masked_fill(~level_valid.unsqueeze(-1), 0.0)
            contribution = self._level_contribution(
                quantized, level_index, valid_mask=valid_mask
            )
            cumulative = cumulative + contribution
            outputs.append(cumulative.clone())
            offset += level_length
        return tuple(outputs)

    @torch.no_grad()
    def decode(
        self, indices: Tensor, num_levels: int | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Decode packed discrete codes into one cumulative latent sequence."""
        prefixes = self.decode_prefixes(indices, valid_mask=valid_mask)
        if num_levels is None:
            num_levels = len(prefixes)
        if not 1 <= num_levels <= len(prefixes):
            raise ValueError("num_levels is outside the available hierarchy")
        return prefixes[num_levels - 1]
