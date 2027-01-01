"""Haar-wavelet analysis and EMA-quantized Stage-2 latent tokenizer."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import NCMTokenizerConfig
from .model import Decoder, Encoder
from .quantizer import EMAVectorQuantizer


_HAAR_SCALE = 2.0 ** -0.5


class HaarWaveletTransform(nn.Module):
    """Multi-level, one-dimensional orthonormal Haar transform over sequence T."""

    def __init__(self, levels: int) -> None:
        super().__init__()
        if levels <= 0:
            raise ValueError("levels must be positive")
        self.levels = int(levels)

    @property
    def num_bands(self) -> int:
        return self.levels + 1

    def analyze(
        self, values: Tensor, valid_mask: Tensor | None = None
    ) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        """Return coarse-to-fine coefficients and propagated validity masks.

        Coefficients are ordered [A_L, D_L, D_(L-1), ..., D_1]. A coefficient
        is valid whenever its original receptive interval contains a valid
        token; padded positions are zeroed by the encoder before analysis.
        """
        if values.ndim != 3:
            raise ValueError("values must have shape [batch, length, dimension]")
        batch, length, _ = values.shape
        divisor = 1 << self.levels
        if length % divisor:
            raise ValueError(
                f"sequence length {length} must be divisible by 2**levels={divisor}"
            )
        if valid_mask is None:
            current_mask = torch.ones(
                batch, length, dtype=torch.bool, device=values.device
            )
        else:
            if valid_mask.shape != (batch, length):
                raise ValueError("valid_mask must have shape [batch, length]")
            current_mask = valid_mask.to(device=values.device, dtype=torch.bool)

        approximation = values
        details: list[Tensor] = []
        detail_masks: list[Tensor] = []
        for _ in range(self.levels):
            even = approximation[:, 0::2, :]
            odd = approximation[:, 1::2, :]
            approximation = (even + odd) * _HAAR_SCALE
            details.append((even - odd) * _HAAR_SCALE)
            current_mask = current_mask[:, 0::2] | current_mask[:, 1::2]
            detail_masks.append(current_mask)

        return (
            (approximation, *reversed(details)),
            (current_mask, *reversed(detail_masks)),
        )

    def synthesize(
        self,
        coefficients: tuple[Tensor, ...] | list[Tensor],
        num_bands: int | None = None,
    ) -> Tensor:
        """Invert the transform using a coarse-to-fine prefix of coefficient bands.

        Prefix 1 contains only A_L. Prefix 2 adds D_L. The final prefix
        contains every detail band and exactly reconstructs the input.
        Omitted detail coefficients are set to zero.
        """
        if len(coefficients) != self.num_bands:
            raise ValueError(
                f"expected {self.num_bands} coefficient bands, got {len(coefficients)}"
            )
        if num_bands is None:
            num_bands = self.num_bands
        if not 1 <= num_bands <= self.num_bands:
            raise ValueError(f"num_bands must be in [1, {self.num_bands}]")

        approximation = coefficients[0]
        if approximation.ndim != 3:
            raise ValueError("coefficient bands must be rank-3 tensors")
        for band_index in range(1, self.num_bands):
            detail = coefficients[band_index]
            expected_shape = (
                approximation.shape[0],
                approximation.shape[1],
                approximation.shape[2],
            )
            if tuple(detail.shape) != expected_shape:
                raise ValueError(
                    f"band {band_index} shape {tuple(detail.shape)} "
                    f"does not match expected {expected_shape}"
                )
            if band_index >= num_bands:
                detail = torch.zeros_like(detail)
            even = (approximation + detail) * _HAAR_SCALE
            odd = (approximation - detail) * _HAAR_SCALE
            approximation = torch.stack((even, odd), dim=2).flatten(1, 2)
        return approximation


@dataclass
class WaveletTokenizerOutput:
    logits: Tensor
    band_indices: tuple[Tensor, ...]
    band_masks: tuple[Tensor, ...]
    commitment_loss: Tensor
    z_hat_st: Tensor
    selected_bands: int
    perplexities: tuple[Tensor, ...]


class WaveletQuantizedAutoencoder(nn.Module):
    """Stage-2 autoencoder with fixed Haar bands and one EMA codebook per band.

    This is not an NCM residual quantizer: bands are obtained from a fixed
    orthonormal transform, quantized independently, and recombined only by
    the inverse wavelet transform.
    """

    def __init__(
        self,
        config: NCMTokenizerConfig,
        *,
        wavelet_levels: int = 3,
        codebook_size: int = 4096,
        ema_decay: float | None = None,
        ema_epsilon: float | None = None,
        restart_threshold: float | None = None,
    ) -> None:
        super().__init__()
        if wavelet_levels <= 0:
            raise ValueError("wavelet_levels must be positive")
        if config.context_length % (1 << wavelet_levels):
            raise ValueError("context_length must be divisible by 2**wavelet_levels")
        if codebook_size < 2:
            raise ValueError("codebook_size must be at least 2")
        self.config = config
        self.wavelet = HaarWaveletTransform(wavelet_levels)
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)
        self.commitment_cost = float(config.commitment_cost)
        self.codebook_size = int(codebook_size)
        decay = config.ema_decay if ema_decay is None else float(ema_decay)
        epsilon = config.ema_epsilon if ema_epsilon is None else float(ema_epsilon)
        restart = (
            config.restart_threshold
            if restart_threshold is None
            else float(restart_threshold)
        )
        self.codebooks = nn.ModuleList(
            EMAVectorQuantizer(
                codebook_size, config.embed_dim, decay, epsilon, restart
            )
            for _ in range(self.wavelet.num_bands)
        )

    @property
    def num_bands(self) -> int:
        return self.wavelet.num_bands

    def _padding_mask(
        self, input_ids: Tensor, attention_mask: Tensor | None
    ) -> Tensor:
        if attention_mask is None:
            return input_ids.eq(self.config.pad_token_id)
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must match input_ids shape")
        return ~attention_mask.to(device=input_ids.device, dtype=torch.bool)

    def quantize_bands(
        self,
        coefficients: tuple[Tensor, ...],
        masks: tuple[Tensor, ...],
    ) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...], tuple[Tensor, ...], Tensor]:
        quantized_bands: list[Tensor] = []
        indices: list[Tensor] = []
        perplexities: list[Tensor] = []
        commitment_losses: list[Tensor] = []

        for values, valid, codebook in zip(coefficients, masks, self.codebooks):
            quantized, band_ids, perplexity = codebook(values, valid_mask=valid)
            quantized = quantized.masked_fill(~valid.unsqueeze(-1), 0.0)
            straight_through = values + (quantized - values).detach()
            valid_scalars = valid.unsqueeze(-1).expand_as(values)
            if bool(valid.any()):
                commitment = (
                    values.float() - quantized.detach().float()
                ).square()[valid_scalars].mean()
            else:
                commitment = values.float().sum() * 0.0
            quantized_bands.append(straight_through)
            indices.append(band_ids)
            perplexities.append(perplexity)
            commitment_losses.append(commitment)

        return (
            tuple(quantized_bands),
            tuple(indices),
            tuple(perplexities),
            torch.stack(commitment_losses).mean(),
        )

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        selected_bands: int | None = None,
    ) -> WaveletTokenizerOutput:
        if input_ids.ndim != 2 or input_ids.shape[1] != self.config.context_length:
            raise ValueError(
                f"input_ids must have shape [batch, {self.config.context_length}]"
            )
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must use torch.long")
        if input_ids.shape[0] == 0:
            raise ValueError("batch must not be empty")
        if selected_bands is None:
            selected_bands = self.num_bands
        if not 1 <= selected_bands <= self.num_bands:
            raise ValueError(f"selected_bands must be in [1, {self.num_bands}]")

        padding_mask = self._padding_mask(input_ids, attention_mask)
        features = self.encoder(input_ids, padding_mask)
        coefficients, masks = self.wavelet.analyze(features, ~padding_mask)
        quantized, indices, perplexities, commitment_loss = self.quantize_bands(
            coefficients, masks
        )
        selected_latents = self.wavelet.synthesize(
            quantized, num_bands=selected_bands
        )
        full_latents = self.wavelet.synthesize(quantized)
        logits = self.decoder(selected_latents, padding_mask)
        return WaveletTokenizerOutput(
            logits=logits,
            band_indices=indices,
            band_masks=masks,
            commitment_loss=commitment_loss,
            z_hat_st=full_latents,
            selected_bands=selected_bands,
            perplexities=perplexities,
        )

    @torch.no_grad()
    def decode_prefixes(
        self,
        band_indices: tuple[Tensor, ...] | list[Tensor],
        attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, ...]:
        """Decode every coarse-to-fine coefficient prefix from discrete indices."""
        if len(band_indices) != self.num_bands:
            raise ValueError(
                f"expected {self.num_bands} code-index bands, got {len(band_indices)}"
            )
        batch = band_indices[0].shape[0]
        device = band_indices[0].device
        if attention_mask is None:
            valid = torch.ones(
                batch, self.config.context_length, dtype=torch.bool, device=device
            )
        else:
            if attention_mask.shape != (batch, self.config.context_length):
                raise ValueError("attention_mask must match [batch, context_length]")
            valid = attention_mask.to(device=device, dtype=torch.bool)

        dummy = torch.zeros(
            batch,
            self.config.context_length,
            self.config.embed_dim,
            device=device,
            dtype=self.codebooks[0].embedding.dtype,
        )
        _, masks = self.wavelet.analyze(dummy, valid)
        coefficients: list[Tensor] = []
        for ids, mask, codebook in zip(band_indices, masks, self.codebooks):
            if ids.shape != mask.shape:
                raise ValueError("code-index shape does not match its wavelet band")
            if torch.any(ids < 0) or torch.any(ids >= codebook.codebook_size):
                raise ValueError("wavelet code index is outside its codebook")
            values = F.embedding(ids, codebook.embedding)
            coefficients.append(values.masked_fill(~mask.unsqueeze(-1), 0.0))

        padding_mask = ~valid
        return tuple(
            self.decoder(
                self.wavelet.synthesize(tuple(coefficients), num_bands=depth),
                padding_mask,
            )
            for depth in range(1, self.num_bands + 1)
        )
