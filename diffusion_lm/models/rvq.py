"""Multiscale residual VQ: по уровням, EMA-кодовые книги, рестарт мёртвых кодов."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def upsample(t: torch.Tensor, target_len: int) -> torch.Tensor:
    """Nearest-апсемпл вдоль оси последовательности (кратно, как в VAR)."""
    n = t.shape[1]
    if n == target_len:
        return t
    if target_len % n != 0:
        raise ValueError(f"Длина {target_len} не кратна {n}")
    return t.repeat_interleave(target_len // n, dim=1)


class EMAVectorQuantizer(nn.Module):
    def __init__(
        self,
        num_codes: int,
        dim: int,
        decay: float = 0.99,
        eps: float = 1e-5,
        restart_every: int = 500,
        restart_threshold: float = 1.0,
    ):
        super().__init__()
        self.num_codes = num_codes
        self.dim = dim
        self.decay = decay
        self.eps = eps
        self.restart_every = restart_every
        self.restart_threshold = restart_threshold
        embed = torch.randn(num_codes, dim)
        self.register_buffer("embed", embed)
        self.register_buffer("ema_count", torch.ones(num_codes))
        self.register_buffer("ema_weight", embed.clone())
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))

    def forward(self, x: torch.Tensor):
        """x: (B, N, D) → quantized (straight-through), indices (B, N), commitment loss."""
        B, N, D = x.shape
        flat = x.reshape(-1, D)
        dist = (
            flat.pow(2).sum(1, keepdim=True)
            - 2 * flat @ self.embed.t()
            + self.embed.pow(2).sum(1)
        )
        idx = dist.argmin(dim=1)
        q = self.embed[idx].view(B, N, D)

        if self.training:
            with torch.no_grad():
                counts = torch.bincount(idx, minlength=self.num_codes).to(flat.dtype)
                sums = torch.zeros_like(self.ema_weight)
                sums.index_add_(0, idx, flat.detach())
                self.ema_count.mul_(self.decay).add_(counts, alpha=1 - self.decay)
                self.ema_weight.mul_(self.decay).add_(sums, alpha=1 - self.decay)
                n = self.ema_count.sum()
                smoothed = (self.ema_count + self.eps) / (n + self.num_codes * self.eps) * n
                self.embed.copy_(self.ema_weight / smoothed.unsqueeze(1))
                self.steps += 1
                if self.restart_every > 0 and int(self.steps) % self.restart_every == 0:
                    self._restart_dead(flat.detach())

        commit = F.mse_loss(x, q.detach())
        q_st = x + (q - x).detach()
        return q_st, idx.view(B, N), commit

    @torch.no_grad()
    def _restart_dead(self, flat: torch.Tensor):
        dead = (self.ema_count < self.restart_threshold).nonzero(as_tuple=True)[0]
        if dead.numel() == 0:
            return
        pick = torch.randint(0, flat.shape[0], (dead.numel(),), device=flat.device)
        new = flat[pick]
        self.embed[dead] = new
        self.ema_weight[dead] = new
        self.ema_count[dead] = 1.0

    @torch.no_grad()
    def perplexity(self) -> float:
        p = self.ema_count / self.ema_count.sum()
        return float(torch.exp(-(p * (p + 1e-10).log()).sum()))

    @torch.no_grad()
    def lookup(self, idx: torch.Tensor) -> torch.Tensor:
        return self.embed[idx]


class MultiscaleRVQ(nn.Module):
    """Иерархия: уровень k квантует остаток после реконструкции уровней < k.

    forward(zs) возвращает накопленные реконструкции по уровням, коды и commitment.
    """

    def __init__(self, levels: list[int], dim: int, num_codes: int, cfg):
        super().__init__()
        self.levels = levels
        self.quantizers = nn.ModuleList([
            EMAVectorQuantizer(
                num_codes, dim,
                decay=cfg.decay,
                restart_every=cfg.restart_every,
                restart_threshold=cfg.restart_threshold,
            )
            for _ in levels
        ])

    def forward(self, zs: list[torch.Tensor]):
        cums: list[torch.Tensor] = []
        codes: list[torch.Tensor] = []
        commit = zs[0].new_zeros(())
        prev = None
        for k, z in enumerate(zs):
            base = upsample(prev, z.shape[1]) if prev is not None else torch.zeros_like(z)
            residual = z - base
            q, idx, c = self.quantizers[k](residual)
            prev = base + q
            cums.append(prev)
            codes.append(idx)
            commit = commit + c
        return cums, codes, commit / len(zs)

    @torch.no_grad()
    def reconstruct(self, codes: list[torch.Tensor], upto_level: int) -> torch.Tensor:
        """Собирает накопленную реконструкцию из кодов (без энкодера), уровни 1..upto_level."""
        prev = None
        for k in range(upto_level):
            q = self.quantizers[k].lookup(codes[k])
            base = upsample(prev, q.shape[1]) if prev is not None else torch.zeros_like(q)
            prev = base + q
        return prev

    def perplexities(self) -> list[float]:
        return [q.perplexity() for q in self.quantizers]
