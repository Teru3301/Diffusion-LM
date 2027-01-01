"""Configuration for the Russian NCM tokenizer."""

from __future__ import annotations

from dataclasses import asdict, dataclass


def default_levels(context_length: int) -> tuple[int, ...]:
    """Return a 12-level coarse-to-fine ladder ending at context_length.

    The default ratios follow the released 128-position TinyStories ladder,
    scaled to the requested context length. Duplicate positions are removed.
    """
    if context_length < 2:
        raise ValueError("context_length must be at least 2")
    reference = (1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128)
    # The coarsest level is one global code at every context length.
    scaled = [1, *[round(value * context_length / 128) for value in reference[1:]]]
    levels: list[int] = []
    for value in scaled:
        value = min(value, context_length)
        if not levels or value > levels[-1]:
            levels.append(value)
    if levels[-1] != context_length:
        levels.append(context_length)
    return tuple(levels)


@dataclass(frozen=True)
class NCMTokenizerConfig:
    """VQ-VAE tokenizer configuration.

    Defaults are an intentionally smaller training configuration than the
    released TinyStories checkpoint, to fit an 8 GB consumer GPU. The NCM
    operations (residual quantization, per-level codebooks, cumulative
    reconstruction and random fine-level truncation) are preserved.
    """

    vocab_size: int = 16_000
    context_length: int = 256
    embed_dim: int = 256
    n_heads: int = 8
    encoder_layers: int = 0
    decoder_layers: int = 1
    use_qk_norm: bool = False
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    codebook_sizes: tuple[int, ...] = (4096,) * 12
    levels: tuple[int, ...] | None = None
    commitment_cost: float = 0.25
    ema_decay: float = 0.99
    ema_epsilon: float = 1e-5
    restart_threshold: float = 0.0
    quant_resi_ratio: float = 0.5
    pre_quant_groupnorm: int = 8
    learned_l1_sampling: bool = False
    learned_l1_cascade: bool = False
    learned_l1_cascade_base: int = 4
    learned_l1_cascade_norm: bool = False
    learned_l1_cascade_norm_final: bool = False
    fine_drop_prob: float = 0.5
    fine_drop_min_keep: int = 1
    pad_token_id: int = 0

    def __post_init__(self) -> None:
        if self.levels is None:
            object.__setattr__(self, "levels", default_levels(self.context_length))

        positive = {
            "vocab_size": self.vocab_size,
            "context_length": self.context_length,
            "embed_dim": self.embed_dim,
            "n_heads": self.n_heads,
            "decoder_layers": self.decoder_layers,
            "pre_quant_groupnorm": self.pre_quant_groupnorm,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.encoder_layers < 0:
            raise ValueError("encoder_layers cannot be negative")
        if self.embed_dim % self.n_heads != 0:
            raise ValueError("embed_dim must be divisible by n_heads")
        if self.embed_dim % self.pre_quant_groupnorm != 0:
            raise ValueError("embed_dim must be divisible by pre_quant_groupnorm")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not 0.0 <= self.fine_drop_prob <= 1.0:
            raise ValueError("fine_drop_prob must be in [0, 1]")
        if not 0.0 <= self.quant_resi_ratio <= 1.0:
            raise ValueError("quant_resi_ratio must be in [0, 1]")
        if self.learned_l1_cascade_base < 2:
            raise ValueError("learned_l1_cascade_base must be at least 2")
        if self.learned_l1_cascade and not self.learned_l1_sampling:
            raise ValueError(
                "learned_l1_cascade requires learned_l1_sampling"
            )
        if (
            self.learned_l1_cascade_norm or self.learned_l1_cascade_norm_final
        ) and (self.embed_dim % 8 != 0 or self.embed_dim // 8 < 2):
            raise ValueError(
                "learned L1 cascade GroupNorm requires embed_dim divisible by 8 "
                "and at least 16"
            )
        if not 0.0 <= self.commitment_cost:
            raise ValueError("commitment_cost cannot be negative")
        if not 0.0 < self.ema_decay < 1.0:
            raise ValueError("ema_decay must be in (0, 1)")
        if self.ema_epsilon <= 0.0:
            raise ValueError("ema_epsilon must be positive")
        if self.restart_threshold < 0.0:
            raise ValueError("restart_threshold cannot be negative")
        if not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("pad_token_id must be within the vocabulary")
        if len(self.levels) < 2:
            raise ValueError("at least two residual levels are required")
        if self.levels[-1] != self.context_length:
            raise ValueError("the final level must equal context_length")
        if any(level <= 0 or level > self.context_length for level in self.levels):
            raise ValueError("every level must be in [1, context_length]")
        if any(a >= b for a, b in zip(self.levels, self.levels[1:])):
            raise ValueError("levels must be strictly increasing")
        if (
            self.learned_l1_sampling
            and self.context_length % self.levels[0] != 0
        ):
            raise ValueError(
                "learned L1 sampling requires context_length to be "
                "divisible by the first level length"
            )
        if len(self.codebook_sizes) != len(self.levels):
            raise ValueError("codebook_sizes must have one entry per level")
        if any(size < 2 for size in self.codebook_sizes):
            raise ValueError("every codebook must contain at least two codes")
        if not 1 <= self.fine_drop_min_keep <= len(self.levels):
            raise ValueError("fine_drop_min_keep must be in [1, number of levels]")
        if self.mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive")

    @property
    def num_levels(self) -> int:
        return len(self.levels)

    @property
    def total_codes(self) -> int:
        return sum(self.levels)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "NCMTokenizerConfig":
        values = dict(values)
        for key in ("levels", "codebook_sizes"):
            if key in values and values[key] is not None:
                values[key] = tuple(values[key])
        return cls(**values)
