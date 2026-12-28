"""Этап 1: multiscale RVQ-токенизатор (энкодер + декодер, NCM stage 1).

S = иерархия дискретных кодов: уровень 1 — грубый «смысл», далее детали.
Nested dropout: декодер учится восстанавливать текст с любого уровня иерархии.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig, RVQConfig
from .rvq import MultiscaleRVQ, upsample
from .transformer import Resampler, TransformerStack


class MultiscaleRVQTokenizer(nn.Module):
    def __init__(self, mcfg: ModelConfig, rcfg: RVQConfig):
        super().__init__()
        self.cfg = mcfg
        self.seq_len = mcfg.levels[-1]
        self.n_levels = len(mcfg.levels)
        for a, b in zip(mcfg.levels, mcfg.levels[1:]):
            if b % a != 0:
                raise ValueError(f"Длины уровней должны быть кратны: {mcfg.levels}")

        self.embed = nn.Embedding(mcfg.vocab_size, mcfg.d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, self.seq_len, mcfg.d_model) * 0.02)
        self.encoder = TransformerStack(mcfg.encoder_layers, mcfg.d_model, mcfg.n_heads, mcfg.dropout)
        self.resamplers = nn.ModuleList([
            Resampler(n, mcfg.d_model, mcfg.n_heads, mcfg.dropout) for n in mcfg.levels
        ])
        self.rvq = MultiscaleRVQ(mcfg.levels, mcfg.d_model, mcfg.num_codes, rcfg)
        self.pos_dec = nn.Parameter(torch.randn(1, self.seq_len, mcfg.d_model) * 0.02)
        self.decoder = TransformerStack(mcfg.decoder_layers, mcfg.d_model, mcfg.n_heads, mcfg.dropout)
        self.lm_head = nn.Linear(mcfg.d_model, mcfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self.commit_beta = rcfg.commit_beta

    def forward(self, input_ids: torch.Tensor, cutoff: int | None = None):
        """input_ids: (B, L). cutoff — уровень nested dropout (None: случайный при train, K при eval)."""
        B, L = input_ids.shape
        if L != self.seq_len:
            raise ValueError(f"Ожидалась длина {self.seq_len}, получено {L}")
        h = self.encoder(self.embed(input_ids) + self.pos_enc)
        zs = [r(h) for r in self.resamplers]
        cums, codes, commit = self.rvq(zs)

        if cutoff is None:
            cutoff = int(torch.randint(1, self.n_levels + 1, ())) if self.training else self.n_levels
        z_dec = upsample(cums[cutoff - 1], self.seq_len)
        logits = self.lm_head(self.decoder(z_dec + self.pos_dec))

        ce = F.cross_entropy(logits.reshape(-1, self.cfg.vocab_size), input_ids.reshape(-1))
        loss = ce + self.commit_beta * commit
        return {
            "loss": loss,
            "ce": ce.detach(),
            "commit": commit.detach(),
            "logits": logits,
            "codes": codes,
            "cutoff": cutoff,
        }

    @torch.no_grad()
    def encode(self, input_ids: torch.Tensor) -> list[torch.Tensor]:
        """Текст → S: список кодов по уровням, каждый (B, levels[k])."""
        h = self.encoder(self.embed(input_ids) + self.pos_enc)
        zs = [r(h) for r in self.resamplers]
        _, codes, _ = self.rvq(zs)
        return codes

    @torch.no_grad()
    def decode(self, codes: list[torch.Tensor], upto_level: int | None = None) -> torch.Tensor:
        """S → текст (argmax): из кодов уровней 1..upto_level."""
        upto = upto_level or len(codes)
        z = upsample(self.rvq.reconstruct(codes, upto), self.seq_len)
        logits = self.lm_head(self.decoder(z + self.pos_dec))
        return logits.argmax(dim=-1)
