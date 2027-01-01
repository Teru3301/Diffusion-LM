"""Product-quantized Haar bands for a higher-capacity frozen Wavelet baseline."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .config import NCMTokenizerConfig
from .model import Decoder, Encoder
from .quantizer import EMAVectorQuantizer
from .wavelet import HaarWaveletTransform


class ProductQuantizedBand(nn.Module):
    """Split each coefficient vector into subspaces with independent codebooks."""

    def __init__(
        self,
        embed_dim: int,
        *,
        num_subspaces: int = 8,
        codebook_size: int = 256,
        ema_decay: float = 0.99,
        ema_epsilon: float = 1e-5,
        restart_threshold: float = 0.0,
    ) -> None:
        super().__init__()
        if num_subspaces <= 0 or embed_dim % num_subspaces:
            raise ValueError("embed_dim must be divisible by positive num_subspaces")
        if codebook_size < 2:
            raise ValueError("codebook_size must be at least 2")
        self.embed_dim = int(embed_dim)
        self.num_subspaces = int(num_subspaces)
        self.subspace_dim = self.embed_dim // self.num_subspaces
        self.codebook_size = int(codebook_size)
        self.codebooks = nn.ModuleList(
            EMAVectorQuantizer(
                self.codebook_size,
                self.subspace_dim,
                ema_decay,
                ema_epsilon,
                restart_threshold,
            )
            for _ in range(self.num_subspaces)
        )

    def forward(
        self, values: Tensor, valid_mask: Tensor
    ) -> tuple[Tensor, Tensor, tuple[Tensor, ...]]:
        if values.ndim != 3 or values.shape[-1] != self.embed_dim:
            raise ValueError(
                f"values must have shape [batch, length, {self.embed_dim}]"
            )
        if valid_mask.shape != values.shape[:2]:
            raise ValueError("valid_mask must match values [batch, length]")
        chunks = values.reshape(
            values.shape[0], values.shape[1], self.num_subspaces, self.subspace_dim
        )
        quantized_chunks: list[Tensor] = []
        indices: list[Tensor] = []
        perplexities: list[Tensor] = []
        for subspace, codebook in enumerate(self.codebooks):
            quantized, subspace_ids, perplexity = codebook(
                chunks[:, :, subspace, :], valid_mask=valid_mask
            )
            quantized_chunks.append(
                quantized.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
            )
            indices.append(subspace_ids)
            perplexities.append(perplexity)
        quantized_values = torch.stack(quantized_chunks, dim=2).reshape_as(values)
        packed_indices = torch.stack(indices, dim=-1)
        return quantized_values, packed_indices, tuple(perplexities)


class WaveletProductQuantizedAutoencoder(nn.Module):
    """Fixed Haar + product VQ per band, with the original Stage-1 encoder/decoder."""

    def __init__(
        self,
        config: NCMTokenizerConfig,
        *,
        wavelet_levels: int = 3,
        num_subspaces: int = 8,
        codebook_size: int = 256,
        ema_decay: float | None = None,
        ema_epsilon: float | None = None,
        restart_threshold: float | None = None,
    ) -> None:
        super().__init__()
        if wavelet_levels <= 0:
            raise ValueError("wavelet_levels must be positive")
        if config.context_length % (1 << wavelet_levels):
            raise ValueError("context_length must be divisible by 2**wavelet_levels")
        if num_subspaces <= 0 or config.embed_dim % num_subspaces:
            raise ValueError("embed_dim must be divisible by positive num_subspaces")
        if codebook_size < 2:
            raise ValueError("codebook_size must be at least 2")
        decay = config.ema_decay if ema_decay is None else float(ema_decay)
        epsilon = config.ema_epsilon if ema_epsilon is None else float(ema_epsilon)
        restart = (
            config.restart_threshold
            if restart_threshold is None
            else float(restart_threshold)
        )
        self.config = config
        self.wavelet = HaarWaveletTransform(wavelet_levels)
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)
        self.num_subspaces = int(num_subspaces)
        self.codebook_size = int(codebook_size)
        self.band_quantizers = nn.ModuleList(
            ProductQuantizedBand(
                config.embed_dim,
                num_subspaces=self.num_subspaces,
                codebook_size=self.codebook_size,
                ema_decay=decay,
                ema_epsilon=epsilon,
                restart_threshold=restart,
            )
            for _ in range(self.wavelet.num_bands)
        )

    @property
    def num_bands(self) -> int:
        return self.wavelet.num_bands

    @property
    def bits_per_sequence(self) -> int:
        bits_per_index = (self.codebook_size - 1).bit_length()
        return (
            self.config.context_length
            * self.num_subspaces
            * bits_per_index
        )

    @property
    def codebooks(self) -> tuple[EMAVectorQuantizer, ...]:
        return tuple(
            codebook
            for band in self.band_quantizers
            for codebook in band.codebooks
        )

    @torch.no_grad()
    def quantize_coefficients(
        self,
        coefficients: tuple[Tensor, ...],
        masks: tuple[Tensor, ...],
    ) -> tuple[
        tuple[Tensor, ...],
        tuple[Tensor, ...],
        tuple[tuple[Tensor, ...], ...],
    ]:
        if len(coefficients) != self.num_bands or len(masks) != self.num_bands:
            raise ValueError("coefficient and mask tuples must contain every wavelet band")
        quantized_bands: list[Tensor] = []
        indices: list[Tensor] = []
        perplexities: list[tuple[Tensor, ...]] = []
        for values, valid, quantizer in zip(
            coefficients, masks, self.band_quantizers
        ):
            quantized, band_ids, band_perplexities = quantizer(values, valid)
            quantized_bands.append(quantized)
            indices.append(band_ids)
            perplexities.append(band_perplexities)
        return tuple(quantized_bands), tuple(indices), tuple(perplexities)
