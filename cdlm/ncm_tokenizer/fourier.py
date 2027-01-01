"""Shape-preserving real Fourier transforms and product-quantized text latents."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import NCMTokenizerConfig
from .model import Decoder, Encoder
from .quantizer import EMAVectorQuantizer

FOURIER_MODES = ("sequence", "channels", "both")


def real_fourier_basis(length: int) -> Tensor:
    """Orthonormal real DFT basis: DC, cosine/sine pairs, and Nyquist."""
    if length <= 0:
        raise ValueError("length must be positive")
    positions = torch.arange(length, dtype=torch.float64)
    rows = [torch.full((length,), 1.0 / math.sqrt(length), dtype=torch.float64)]
    for frequency in range(1, (length + 1) // 2):
        angle = 2.0 * math.pi * frequency * positions / length
        scale = math.sqrt(2.0 / length)
        rows.extend((scale * torch.cos(angle), scale * torch.sin(angle)))
    if length % 2 == 0:
        rows.append(torch.cos(math.pi * positions) / math.sqrt(length))
    result = torch.stack(rows).float()
    if result.shape != (length, length):
        raise RuntimeError("invalid real Fourier basis shape")
    return result


class RealFourierTransform(nn.Module):
    """Fast orthonormal real DFT on sequence, channel, or both axes.

    Internally uses torch.fft.rfft/irfft and packs real/imaginary components
    into a real coefficient axis. This is equivalent to real_fourier_basis()
    but avoids dense O(N^2) basis multiplication during GPU training.
    """

    def __init__(self, sequence_length: int, feature_dim: int, mode: str):
        super().__init__()
        if mode not in FOURIER_MODES:
            raise ValueError(f"mode must be one of {FOURIER_MODES}")
        if sequence_length <= 0 or feature_dim <= 0:
            raise ValueError("transform dimensions must be positive")
        self.sequence_length = int(sequence_length)
        self.feature_dim = int(feature_dim)
        self.mode = mode

    @staticmethod
    def _stable(values: Tensor) -> Tensor:
        return values.float() if values.dtype in (torch.float16, torch.bfloat16) else values

    @staticmethod
    def _rfft_real(values: Tensor, dim: int) -> Tensor:
        length = values.shape[dim]
        spectrum = torch.fft.rfft(values, dim=dim, norm="ortho")
        parts = [spectrum.select(dim, 0).real]
        scale = math.sqrt(2.0)
        for frequency in range(1, (length + 1) // 2):
            component = spectrum.select(dim, frequency)
            parts.extend((component.real * scale, -component.imag * scale))
        if length % 2 == 0:
            parts.append(spectrum.select(dim, length // 2).real)
        return torch.stack(parts, dim=dim)

    @staticmethod
    def _irfft_real(coefficients: Tensor, dim: int, length: int) -> Tensor:
        parts = list(coefficients.unbind(dim=dim))
        spectrum_parts = [
            torch.complex(parts[0], torch.zeros_like(parts[0]))
        ]
        scale = math.sqrt(2.0)
        cursor = 1
        for _ in range(1, (length + 1) // 2):
            real = parts[cursor] / scale
            imag = -parts[cursor + 1] / scale
            spectrum_parts.append(torch.complex(real, imag))
            cursor += 2
        if length % 2 == 0:
            spectrum_parts.append(
                torch.complex(parts[cursor], torch.zeros_like(parts[cursor]))
            )
            cursor += 1
        if cursor != len(parts):
            raise ValueError("Fourier coefficient axis has an invalid length")
        spectrum = torch.stack(spectrum_parts, dim=dim)
        return torch.fft.irfft(spectrum, n=length, dim=dim, norm="ortho")

    def forward(self, values: Tensor) -> Tensor:
        if values.ndim != 3 or values.shape[1:] != (self.sequence_length, self.feature_dim):
            raise ValueError("expected values with shape [B, sequence_length, feature_dim]")
        original_dtype = values.dtype
        work = self._stable(values)
        if self.mode in ("sequence", "both"):
            work = self._rfft_real(work, dim=1)
        if self.mode in ("channels", "both"):
            work = self._rfft_real(work, dim=2)
        return work.to(original_dtype)

    def inverse(self, coefficients: Tensor) -> Tensor:
        if coefficients.ndim != 3 or coefficients.shape[1:] != (self.sequence_length, self.feature_dim):
            raise ValueError("expected coefficients with shape [B, sequence_length, feature_dim]")
        original_dtype = coefficients.dtype
        work = self._stable(coefficients)
        if self.mode in ("channels", "both"):
            work = self._irfft_real(work, dim=2, length=self.feature_dim)
        if self.mode in ("sequence", "both"):
            work = self._irfft_real(work, dim=1, length=self.sequence_length)
        return work.to(original_dtype)


@dataclass
class FourierTokenizerOutput:
    logits: Tensor
    indices: Tensor
    z_hat: Tensor
    coefficients: Tensor
    quantized_coefficients: Tensor
    commitment_loss: Tensor
    coefficient_mask: Tensor


class FourierProductQuantizer(nn.Module):
    """PQ over every Fourier coefficient row, with independent EMA codebooks."""

    def __init__(
        self,
        embed_dim: int,
        *,
        num_subspaces: int = 8,
        codebook_size: int = 256,
        ema_decay: float = 0.9801,
        ema_epsilon: float = 1e-5,
        restart_threshold: float = 0.0,
    ):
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
                self.codebook_size, self.subspace_dim,
                ema_decay, ema_epsilon, restart_threshold,
            )
            for _ in range(self.num_subspaces)
        )

    def forward(self, coefficients: Tensor, valid_mask: Tensor):
        if coefficients.ndim != 3 or coefficients.shape[-1] != self.embed_dim:
            raise ValueError("coefficient tensor has an invalid feature dimension")
        if valid_mask.shape != coefficients.shape[:2]:
            raise ValueError("valid_mask must match coefficient rows")
        chunks = coefficients.reshape(
            coefficients.shape[0], coefficients.shape[1],
            self.num_subspaces, self.subspace_dim,
        )
        quantized_parts, indices = [], []
        commitment_sum = coefficients.float().sum() * 0.0
        valid_scalar_count = 0
        mask = valid_mask.unsqueeze(-1).expand(
            coefficients.shape[0], coefficients.shape[1], self.subspace_dim
        )
        for index, codebook in enumerate(self.codebooks):
            values = chunks[:, :, index, :]
            quantized, ids, _ = codebook(values, valid_mask=valid_mask)
            quantized = quantized.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
            if bool(valid_mask.any()):
                commitment_sum = commitment_sum + (
                    values.float() - quantized.detach().float()
                ).square().masked_select(mask).sum()
                valid_scalar_count += int(mask.sum().item())
            straight_through = values + (quantized - values).detach()
            quantized_parts.append(straight_through.masked_fill(
                ~valid_mask.unsqueeze(-1), 0.0
            ))
            indices.append(ids)
        quantized_values = torch.stack(quantized_parts, dim=2).reshape_as(coefficients)
        commitment = commitment_sum / max(valid_scalar_count, 1)
        return quantized_values, torch.stack(indices, dim=-1), commitment

    @torch.no_grad()
    def decode(self, indices: Tensor, valid_mask: Tensor | None = None) -> Tensor:
        if indices.ndim != 3 or indices.shape[-1] != self.num_subspaces:
            raise ValueError("indices must have shape [B, T, num_subspaces]")
        batch, length, _ = indices.shape
        if valid_mask is not None and valid_mask.shape != (batch, length):
            raise ValueError("valid_mask does not match indices")
        parts = []
        for subspace, codebook in enumerate(self.codebooks):
            ids = indices[:, :, subspace]
            if torch.any(ids < 0) or torch.any(ids >= self.codebook_size):
                raise ValueError("code index is outside the codebook")
            values = F.embedding(ids, codebook.embedding)
            if valid_mask is not None:
                values = values.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
            parts.append(values)
        return torch.stack(parts, dim=2).reshape(batch, length, self.embed_dim)


class FourierTokenizer(nn.Module):
    """Continuous encoder -> real Fourier basis -> PQ -> inverse -> text decoder."""

    def __init__(
        self,
        config: NCMTokenizerConfig,
        *,
        mode: str,
        num_subspaces: int = 8,
        codebook_size: int = 256,
        ema_decay: float | None = None,
        ema_epsilon: float | None = None,
        restart_threshold: float | None = None,
    ):
        super().__init__()
        if config.embed_dim % num_subspaces:
            raise ValueError("embed_dim must be divisible by num_subspaces")
        self.config = config
        self.mode = mode
        self.encoder = Encoder(config)
        self.transform = RealFourierTransform(config.context_length, config.embed_dim, mode)
        self.quantizer = FourierProductQuantizer(
            config.embed_dim,
            num_subspaces=num_subspaces,
            codebook_size=codebook_size,
            ema_decay=config.ema_decay if ema_decay is None else ema_decay,
            ema_epsilon=config.ema_epsilon if ema_epsilon is None else ema_epsilon,
            restart_threshold=(
                config.restart_threshold if restart_threshold is None else restart_threshold
            ),
        )
        self.decoder = Decoder(config)

    def _attention_mask(self, input_ids: Tensor, attention_mask: Tensor | None) -> Tensor:
        if attention_mask is None:
            return input_ids.ne(self.config.pad_token_id)
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must match input_ids")
        return attention_mask.to(device=input_ids.device, dtype=torch.bool)

    def coefficient_valid_mask(self, attention_mask: Tensor) -> Tensor:
        if self.mode == "channels":
            return attention_mask
        # A sequence-frequency coefficient has global support over the chunk.
        return attention_mask.any(dim=1, keepdim=True).expand_as(attention_mask)

    @torch.no_grad()
    def encode_latents(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return PQ indices and dequantized latents without running the text decoder.

        Intended for frozen-tokenizer consumers such as the Merge experiments.
        Keep the tokenizer in evaluation mode so EMA codebooks cannot update.
        """
        was_training = self.training
        try:
            self.eval()
            if input_ids.ndim != 2 or input_ids.shape[1] != self.config.context_length:
                raise ValueError("input_ids must have shape [B, context_length]")
            if input_ids.dtype != torch.long or input_ids.shape[0] == 0:
                raise TypeError("input_ids must be a non-empty torch.long tensor")
            valid_tokens = self._attention_mask(input_ids, attention_mask)
            features = self.encoder(input_ids, ~valid_tokens)
            coefficients = self.transform(features)
            coefficient_mask = self.coefficient_valid_mask(valid_tokens)
            quantized, indices, _ = self.quantizer(coefficients, coefficient_mask)
            return indices, self.transform.inverse(quantized)
        finally:
            self.train(was_training)

    def quantize_latents(
        self,
        latents: Tensor,
        attention_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Quantize merged continuous latents and return ST latents, indices, and loss.

        The tokenizer must be in eval mode: this prevents updates to the frozen
        EMA codebooks while preserving straight-through gradients to latents.
        """
        if self.training or self.quantizer.training:
            raise RuntimeError("quantize_latents requires FourierTokenizer.eval()")
        if latents.ndim != 3 or latents.shape[1:] != (
            self.config.context_length, self.config.embed_dim
        ):
            raise ValueError("latents must have shape [B, context_length, embed_dim]")
        valid_tokens = attention_mask.to(device=latents.device, dtype=torch.bool)
        if valid_tokens.shape != latents.shape[:2]:
            raise ValueError("attention_mask must match latent batch and length")
        coefficients = self.transform(latents)
        coefficient_mask = self.coefficient_valid_mask(valid_tokens)
        quantized, indices, commitment = self.quantizer(coefficients, coefficient_mask)
        return self.transform.inverse(quantized), indices, commitment

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None):
        if input_ids.ndim != 2 or input_ids.shape[1] != self.config.context_length:
            raise ValueError("input_ids must have shape [B, context_length]")
        if input_ids.dtype != torch.long or input_ids.shape[0] == 0:
            raise TypeError("input_ids must be a non-empty torch.long tensor")
        valid_tokens = self._attention_mask(input_ids, attention_mask)
        padding_mask = ~valid_tokens
        features = self.encoder(input_ids, padding_mask)
        coefficients = self.transform(features)
        coefficient_mask = self.coefficient_valid_mask(valid_tokens)
        quantized, indices, commitment = self.quantizer(coefficients, coefficient_mask)
        z_hat = self.transform.inverse(quantized)
        logits = self.decoder(z_hat, padding_mask)
        return FourierTokenizerOutput(
            logits, indices, z_hat, coefficients, quantized, commitment, coefficient_mask
        )

    @torch.no_grad()
    def encode(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        was_training = self.training
        try:
            self.eval()
            return self(input_ids, attention_mask).indices
        finally:
            self.train(was_training)

    @torch.no_grad()
    def decode(self, indices: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        was_training = self.training
        try:
            self.eval()
            batch = indices.shape[0]
            if attention_mask is None:
                valid = torch.ones(
                    batch, self.config.context_length,
                    device=indices.device, dtype=torch.bool,
                )
            else:
                if attention_mask.shape != (batch, self.config.context_length):
                    raise ValueError("attention_mask must have shape [B, context_length]")
                valid = attention_mask.to(device=indices.device, dtype=torch.bool)
            coefficient_mask = self.coefficient_valid_mask(valid)
            coefficients = self.quantizer.decode(indices, coefficient_mask)
            return self.decoder(self.transform.inverse(coefficients), ~valid)
        finally:
            self.train(was_training)
