"""Configuration for the encoder-only CDLM Stage 1 prototype."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EncoderConfig:
    """Shape and capacity settings for :class:`ResidualNCMEncoder`.

    Defaults are deliberately experimental starting points, not frozen
    architectural decisions. ``latent_counts`` partitions one fixed latent
    budget across coarse-to-fine residual levels.
    """

    vocab_size: int = 32_000
    d_model: int = 256
    n_heads: int = 8
    input_layers: int = 4
    level_layers: int = 1
    diagnostic_layers: int = 2
    dim_feedforward: int = 1024
    max_seq_len: int = 256
    latent_counts: tuple[int, ...] = (4, 12, 32, 80)
    dropout: float = 0.1
    pad_token_id: int = 0

    def __post_init__(self) -> None:
        positive_fields = {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "input_layers": self.input_layers,
            "level_layers": self.level_layers,
            "diagnostic_layers": self.diagnostic_layers,
            "dim_feedforward": self.dim_feedforward,
            "max_seq_len": self.max_seq_len,
        }
        for name, value in positive_fields.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")

        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if not self.latent_counts:
            raise ValueError("latent_counts must contain at least one residual level")
        if any(count <= 0 for count in self.latent_counts):
            raise ValueError("every latent level must contain at least one vector")
        if any(a >= b for a, b in zip(self.latent_counts, self.latent_counts[1:])):
            raise ValueError("latent_counts must increase from coarse to fine")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("pad_token_id must be within the vocabulary")

    @property
    def total_latent_budget(self) -> int:
        """Total number of latent vectors across all levels."""
        return sum(self.latent_counts)
