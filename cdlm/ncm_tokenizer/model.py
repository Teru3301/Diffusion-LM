"""NCM VQ-VAE tokenizer: text -> multiscale codes -> reconstructed text."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import NCMTokenizerConfig
from .quantizer import MultiscaleResidualVectorQuantizer, ResidualQuantizerOutput


class Encoder(nn.Module):
    """Token embedding encoder used by the NCM tokenizer."""

    def __init__(self, config: NCMTokenizerConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(
            config.vocab_size, config.embed_dim, padding_idx=config.pad_token_id
        )
        self.position_embedding = nn.Embedding(
            config.context_length, config.embed_dim
        )
        self.dropout = nn.Dropout(config.dropout)

        if config.encoder_layers > 0:
            layer = nn.TransformerEncoderLayer(
                d_model=config.embed_dim,
                nhead=config.n_heads,
                dim_feedforward=int(config.embed_dim * config.mlp_ratio),
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                layer,
                num_layers=config.encoder_layers,
                enable_nested_tensor=False,
            )
            self.output_norm = nn.LayerNorm(config.embed_dim)
        else:
            self.transformer = None
            self.output_norm = nn.Identity()

        self.pre_quant_norm = nn.GroupNorm(
            config.pre_quant_groupnorm, config.embed_dim, affine=False
        )

    def forward(self, input_ids: Tensor, padding_mask: Tensor) -> Tensor:
        batch, length = input_ids.shape
        positions = torch.arange(length, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)[None]
        x = self.dropout(x)
        if self.transformer is not None:
            # MultiheadAttention produces NaNs if every key in a row is masked.
            safe_padding_mask = padding_mask.clone()
            safe_padding_mask[:, 0] &= ~safe_padding_mask.any(dim=1)
            x = self.transformer(x, src_key_padding_mask=safe_padding_mask)
            x = self.output_norm(x)
        x = self.pre_quant_norm(x.transpose(1, 2)).transpose(1, 2)
        return x.masked_fill(padding_mask.unsqueeze(-1), 0.0)


class RMSNorm(nn.Module):
    """RMS normalization used on per-head query/key vectors."""

    def __init__(self, dimension: int, epsilon: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dimension))
        self.epsilon = float(epsilon)

    def forward(self, x: Tensor) -> Tensor:
        original_dtype = x.dtype
        values = x.float()
        inverse_rms = torch.rsqrt(
            values.square().mean(dim=-1, keepdim=True) + self.epsilon
        )
        normalized = values * inverse_rms
        return normalized.to(original_dtype) * self.weight.to(original_dtype)


class QKNormSelfAttention(nn.Module):
    """Bidirectional self-attention with RMSNorm on query and key heads."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.qkv_projection = nn.Linear(self.embed_dim, 3 * self.embed_dim)
        self.output_projection = nn.Linear(self.embed_dim, self.embed_dim)
        self.query_norm = RMSNorm(self.head_dim)
        self.key_norm = RMSNorm(self.head_dim)
        self.attention_dropout = float(dropout)
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, padding_mask: Tensor) -> Tensor:
        batch, sequence_length, _ = x.shape
        q, k, v = self.qkv_projection(x).chunk(3, dim=-1)

        def split_heads(values: Tensor) -> Tensor:
            return values.view(
                batch, sequence_length, self.num_heads, self.head_dim
            ).transpose(1, 2)

        q = self.query_norm(split_heads(q))
        k = self.key_norm(split_heads(k))
        v = split_heads(v)

        # SDPA uses True to mean that a key is allowed to participate.
        # Unmask one key for all-padding rows to avoid undefined softmax output.
        safe_padding_mask = padding_mask.to(dtype=torch.bool).clone()
        if sequence_length:
            safe_padding_mask[:, 0] &= ~safe_padding_mask.any(dim=1)
        allowed_keys = ~safe_padding_mask[:, None, None, :]
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=allowed_keys,
            dropout_p=self.attention_dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).contiguous().view(
            batch, sequence_length, self.embed_dim
        )
        return self.residual_dropout(self.output_projection(attended))


class DecoderBlock(nn.Module):
    """Bidirectional Transformer block; text reconstruction is not autoregressive."""

    def __init__(self, config: NCMTokenizerConfig) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(config.embed_dim)
        self.use_qk_norm = bool(config.use_qk_norm)
        if self.use_qk_norm:
            self.attention = QKNormSelfAttention(
                config.embed_dim, config.n_heads, config.dropout
            )
        else:
            # Keep the original module and state-dict keys for old checkpoints.
            self.attention = nn.MultiheadAttention(
                config.embed_dim,
                config.n_heads,
                dropout=config.dropout,
                batch_first=True,
            )
        self.norm_mlp = nn.LayerNorm(config.embed_dim)
        hidden = int(config.embed_dim * config.mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(config.embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden, config.embed_dim),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: Tensor, padding_mask: Tensor) -> Tensor:
        h = self.norm_attention(x)
        if self.use_qk_norm:
            attended = self.attention(h, padding_mask)
        else:
            attended, _ = self.attention(
                h,
                h,
                h,
                key_padding_mask=padding_mask,
                need_weights=False,
            )
        x = x + attended
        x = x + self.mlp(self.norm_mlp(x))
        return x


class Decoder(nn.Module):
    """Map the cumulative quantized representation back to token logits."""

    def __init__(self, config: NCMTokenizerConfig) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            DecoderBlock(config) for _ in range(config.decoder_layers)
        )
        self.norm = nn.LayerNorm(config.embed_dim)
        self.output_projection = nn.Linear(
            config.embed_dim, config.vocab_size, bias=False
        )

    def forward(self, z_q: Tensor, padding_mask: Tensor) -> Tensor:
        x = z_q
        safe_padding_mask = padding_mask.clone()
        safe_padding_mask[:, 0] &= ~safe_padding_mask.any(dim=1)
        for block in self.blocks:
            x = block(x, safe_padding_mask)
        return self.output_projection(self.norm(x))


@dataclass
class NCMTokenizerOutput:
    logits: Tensor
    indices: Tensor
    z_q: Tensor
    z_hat: Tensor
    commitment_loss: Tensor
    level_indices: tuple[Tensor, ...]
    latent_prefixes: tuple[Tensor, ...]
    perplexities: tuple[Tensor, ...]
    selected_levels: int
    z_hat_st: Tensor
    residual_inputs: tuple[Tensor, ...]


class NCMTokenizer(nn.Module):
    """Multiscale residual VQ-VAE tokenizer for fixed-length Russian text chunks.

    The tokenizer is trained to reconstruct the input token sequence from a
    hierarchy of discrete residual codes. Each hierarchy level has its own
    codebook and sequence length. During training, a prefix-selection policy
    chooses the cumulative hierarchy depth used by the text reconstruction
    decoder. The default policy remains legacy fine-level dropout; a training
    script can explicitly override the selected prefix without changing the
    model configuration.
    """

    def __init__(self, config: NCMTokenizerConfig | None = None) -> None:
        super().__init__()
        self.config = config or NCMTokenizerConfig()
        self.encoder = Encoder(self.config)
        self.quantizer = MultiscaleResidualVectorQuantizer(
            levels=self.config.levels,
            codebook_sizes=self.config.codebook_sizes,
            embed_dim=self.config.embed_dim,
            commitment_cost=self.config.commitment_cost,
            ema_decay=self.config.ema_decay,
            ema_epsilon=self.config.ema_epsilon,
            restart_threshold=self.config.restart_threshold,
            quant_resi_ratio=self.config.quant_resi_ratio,
            fine_drop_prob=self.config.fine_drop_prob,
            fine_drop_min_keep=self.config.fine_drop_min_keep,
            learned_l1_sampling=self.config.learned_l1_sampling,
            learned_l1_cascade=self.config.learned_l1_cascade,
            learned_l1_cascade_base=self.config.learned_l1_cascade_base,
            learned_l1_cascade_norm=self.config.learned_l1_cascade_norm,
            learned_l1_cascade_norm_final=self.config.learned_l1_cascade_norm_final,
        )
        self.decoder = Decoder(self.config)

    def _make_padding_mask(
        self, input_ids: Tensor, attention_mask: Tensor | None
    ) -> Tensor:
        if attention_mask is None:
            return input_ids.eq(self.config.pad_token_id)
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must match input_ids shape")
        return ~attention_mask.to(device=input_ids.device, dtype=torch.bool)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        selected_levels: int | None = None,
        collect_residuals: bool = False,
    ) -> NCMTokenizerOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, context_length]")
        if input_ids.shape[1] != self.config.context_length:
            raise ValueError(
                f"expected context_length={self.config.context_length}, "
                f"got {input_ids.shape[1]}"
            )
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must use torch.long")
        if input_ids.shape[0] == 0:
            raise ValueError("batch must not be empty")

        padding_mask = self._make_padding_mask(input_ids, attention_mask)
        features = self.encoder(input_ids, padding_mask)
        quantized: ResidualQuantizerOutput = self.quantizer(
            features,
            valid_mask=~padding_mask,
            selected_levels=selected_levels,
            collect_residuals=collect_residuals,
        )
        logits = self.decoder(quantized.z_q, padding_mask)
        return NCMTokenizerOutput(
            logits=logits,
            indices=quantized.indices,
            z_q=quantized.z_q,
            z_hat=quantized.z_hat,
            commitment_loss=quantized.commitment_loss,
            level_indices=quantized.level_indices,
            latent_prefixes=quantized.prefixes,
            perplexities=quantized.perplexities,
            selected_levels=quantized.selected_levels,
            z_hat_st=quantized.z_hat_st,
            residual_inputs=quantized.residual_inputs,
        )

    @torch.no_grad()
    def encode(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Return packed discrete codes [B, sum(level_lengths)] without EMA updates."""
        was_training = self.training
        try:
            self.eval()
            padding_mask = self._make_padding_mask(input_ids, attention_mask)
            features = self.encoder(input_ids, padding_mask)
            return self.quantizer(features, valid_mask=~padding_mask).indices
        finally:
            self.train(was_training)

    @torch.no_grad()
    def decode(
        self,
        indices: Tensor,
        num_levels: int | None = None,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        """Return token logits reconstructed from all or the first N code levels."""
        was_training = self.training
        try:
            self.eval()
            if attention_mask is None:
                padding_mask = torch.zeros(
                    indices.shape[0],
                    self.config.context_length,
                    device=indices.device,
                    dtype=torch.bool,
                )
            else:
                if attention_mask.shape != (indices.shape[0], self.config.context_length):
                    raise ValueError("attention_mask must have shape [batch, context_length]")
                padding_mask = ~attention_mask.to(device=indices.device, dtype=torch.bool)
            valid_mask = ~padding_mask
            z_q = self.quantizer.decode(
                indices, num_levels=num_levels, valid_mask=valid_mask
            )
            return self.decoder(z_q, padding_mask)
        finally:
            self.train(was_training)

    @torch.no_grad()
    def decode_multiscales(
        self,
        indices: Tensor,
        attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, ...]:
        """Return token logits for every coarse-to-fine prefix."""
        was_training = self.training
        try:
            self.eval()
            if attention_mask is None:
                valid_mask = torch.ones(
                    indices.shape[0], self.config.context_length,
                    device=indices.device, dtype=torch.bool,
                )
            else:
                if attention_mask.shape != (indices.shape[0], self.config.context_length):
                    raise ValueError("attention_mask must have shape [batch, context_length]")
                valid_mask = attention_mask.to(device=indices.device, dtype=torch.bool)
            latent_prefixes = self.quantizer.decode_prefixes(
                indices, valid_mask=valid_mask
            )
            if attention_mask is None:
                padding_mask = torch.zeros(
                    indices.shape[0],
                    self.config.context_length,
                    device=indices.device,
                    dtype=torch.bool,
                )
            else:
                if attention_mask.shape != (indices.shape[0], self.config.context_length):
                    raise ValueError("attention_mask must have shape [batch, context_length]")
                padding_mask = ~attention_mask.to(device=indices.device, dtype=torch.bool)
            return tuple(
                self.decoder(prefix, padding_mask) for prefix in latent_prefixes
            )
        finally:
            self.train(was_training)
