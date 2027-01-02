"""SRM-inspired fixed-size recurrent memory update for CDLM Merge.

The no-overflow path is a hard identity operation: it only concatenates the
valid memory prefix and incoming chunk prefix. Learned parameters are used
only when the combined stream exceeds the fixed slot budget.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _semi_orthogonal(
    out_features: int,
    in_features: int,
    *,
    generator: torch.Generator,
) -> Tensor:
    """Create a matrix with orthonormal rows (out_features <= in_features)."""
    if out_features > in_features:
        raise ValueError("semi-orthogonal projection requires out_features <= in_features")
    matrix = torch.randn(in_features, out_features, generator=generator)
    q, _ = torch.linalg.qr(matrix, mode="reduced")
    return q.transpose(0, 1).contiguous()


def sinusoidal_clock(length: int, clock_dim: int, max_period: float = 256.0) -> Tensor:
    """Fixed log-spaced sinusoidal clock used for content/time addressing."""
    if length <= 0 or clock_dim < 2 or clock_dim % 2:
        raise ValueError("length must be positive and clock_dim must be positive/even")
    if max_period <= 1:
        raise ValueError("max_period must be greater than one")
    rotors = clock_dim // 2
    periods = torch.logspace(
        math.log10(2.0), math.log10(max_period), steps=rotors, dtype=torch.float32
    )
    positions = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    phase = positions * (2.0 * math.pi / periods.unsqueeze(0))
    scale = 1.0 / math.sqrt(rotors)
    return torch.cat((torch.cos(phase), torch.sin(phase)), dim=-1) * scale


@dataclass
class SRMMergeOutput:
    memory: Tensor
    valid_mask: Tensor
    tracking: Tensor


class StreamingRecurrentMemoryMerge(nn.Module):
    """Chunk-level SRM adaptation with fixed content/time writes and learned reads.

    The two inputs are packed in temporal order: accumulated memory first,
    incoming chunk second. If their combined length is at most the slot budget,
    the output is an exact ordered copy. No learned output transform is applied
    on that path, regardless of the model's parameter values.

    Only true overflow activates the learned associative reader and fixed-size
    compression path. This separation is intentional: Stage A validates the
    identity path and must not train the overflow compressor. A separate,
    overflow-bearing objective is required to train the latter. Until such a
    checkpoint exists, overflow is rejected by default; callers must opt in
    explicitly for research diagnostics or training. A Householder tracking
    vector captures order-sensitive state transitions.

    This is an SRM-inspired CDLM adaptation, not a byte-for-byte reproduction
    of the original SRM model. It carries the tracking vector between Merge
    calls; the associative matrix is rebuilt from the compressed memory tokens
    and the new chunk on each call.
    """

    def __init__(
        self,
        embed_dim: int = 384,
        slots: int = 128,
        *,
        key_dim: int = 64,
        value_dim: int = 256,
        tracking_dim: int = 32,
        clock_dim: int = 64,
        num_heads: int = 8,
        ffn_multiplier: int = 2,
        dropout: float = 0.0,
        retention_init: float = 0.99,
        random_seed: int = 17,
        allow_untrained_overflow: bool = False,
    ) -> None:
        super().__init__()
        if min(embed_dim, slots, key_dim, value_dim, tracking_dim, clock_dim, num_heads) <= 0:
            raise ValueError("all SRM dimensions must be positive")
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if key_dim > embed_dim or key_dim > clock_dim:
            raise ValueError("key_dim must not exceed embed_dim or clock_dim")
        if value_dim > embed_dim:
            raise ValueError("value_dim must not exceed embed_dim")
        if clock_dim % 2:
            raise ValueError("clock_dim must be even")
        if not 0.0 < retention_init < 1.0:
            raise ValueError("retention_init must be in (0, 1)")
        if ffn_multiplier <= 0:
            raise ValueError("ffn_multiplier must be positive")

        self.embed_dim = int(embed_dim)
        self.slots = int(slots)
        self.key_dim = int(key_dim)
        self.value_dim = int(value_dim)
        self.tracking_dim = int(tracking_dim)
        self.clock_dim = int(clock_dim)
        self.max_stream_length = 2 * self.slots
        self.allow_untrained_overflow = bool(allow_untrained_overflow)

        generator = torch.Generator().manual_seed(random_seed)
        self.register_buffer(
            "key_input",
            _semi_orthogonal(key_dim, embed_dim, generator=generator),
        )
        self.register_buffer(
            "key_previous",
            _semi_orthogonal(key_dim, embed_dim, generator=generator),
        )
        self.register_buffer(
            "key_clock",
            _semi_orthogonal(key_dim, clock_dim, generator=generator),
        )
        self.register_buffer(
            "value_input",
            _semi_orthogonal(value_dim, embed_dim, generator=generator),
        )
        self.register_buffer(
            "value_previous",
            _semi_orthogonal(value_dim, embed_dim, generator=generator),
        )
        self.register_buffer(
            "tracking_axis",
            _semi_orthogonal(tracking_dim, embed_dim, generator=generator),
        )
        tracking_initial = torch.randn(tracking_dim, generator=generator)
        tracking_initial = F.normalize(tracking_initial, dim=0, eps=1e-6)
        self.register_buffer("tracking_initial", tracking_initial)
        self.register_buffer(
            "clock_table",
            sinusoidal_clock(self.max_stream_length, clock_dim),
        )

        self.memory_role = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.chunk_role = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.output_queries = nn.Parameter(
            torch.randn(1, slots, embed_dim) * (embed_dim ** -0.5)
        )
        self.query_input = nn.Linear(embed_dim, key_dim, bias=False)
        self.query_clock = nn.Linear(clock_dim, key_dim, bias=False)
        nn.init.orthogonal_(self.query_input.weight)
        nn.init.zeros_(self.query_clock.weight)

        self.retention = nn.Linear(embed_dim, key_dim, bias=True)
        nn.init.zeros_(self.retention.weight)
        with torch.no_grad():
            self.retention.bias.fill_(math.log(-math.log(retention_init)))

        self.tracking_strength = nn.Linear(embed_dim, 1, bias=True)
        nn.init.zeros_(self.tracking_strength.weight)
        nn.init.constant_(self.tracking_strength.bias, math.log(0.95 / 0.05))

        self.readout = nn.Linear(value_dim + tracking_dim + embed_dim, embed_dim)
        self.readout_norm = nn.LayerNorm(embed_dim)
        self.self_attention_norm = nn.LayerNorm(embed_dim)
        self.self_attention = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        hidden = embed_dim * ffn_multiplier
        self.ffn_norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

        # There is deliberately no post-copy residual projection. The copy
        # path must remain exact after arbitrary optimizer updates to the
        # overflow-only compressor.

    def _pack_stream(
        self,
        memory: Tensor,
        chunk: Tensor,
        memory_mask: Tensor,
        chunk_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Pack raw inputs and role-tagged SRM inputs in temporal order."""
        batch, length, dim = memory.shape
        positions = torch.arange(self.max_stream_length, device=memory.device)
        memory_lengths = memory_mask.sum(dim=1)
        chunk_lengths = chunk_mask.sum(dim=1)
        total_lengths = memory_lengths + chunk_lengths
        is_memory = positions.unsqueeze(0) < memory_lengths.unsqueeze(1)
        active = positions.unsqueeze(0) < total_lengths.unsqueeze(1)

        memory_indices = positions.clamp(max=length - 1).view(1, -1).expand(batch, -1)
        chunk_indices = (
            positions.unsqueeze(0) - memory_lengths.unsqueeze(1)
        ).clamp(min=0, max=length - 1)

        memory_values = memory.gather(
            1, memory_indices.unsqueeze(-1).expand(-1, -1, dim)
        )
        chunk_values = chunk.gather(
            1, chunk_indices.unsqueeze(-1).expand(-1, -1, dim)
        )
        raw_values = torch.where(is_memory.unsqueeze(-1), memory_values, chunk_values)
        active_values = active.unsqueeze(-1).to(raw_values.dtype)
        raw_stream = raw_values * active_values

        roles = torch.where(
            is_memory.unsqueeze(-1),
            self.memory_role.expand(batch, self.max_stream_length, -1),
            self.chunk_role.expand(batch, self.max_stream_length, -1),
        )
        srm_stream = (raw_values + roles) * active_values
        return raw_stream, srm_stream, active, total_lengths

    def forward(
        self,
        memory: Tensor,
        chunk: Tensor,
        memory_mask: Tensor,
        chunk_mask: Tensor,
        tracking: Tensor | None = None,
    ) -> SRMMergeOutput:
        if memory.ndim != 3 or chunk.ndim != 3:
            raise ValueError("memory and chunk must have shape [B, slots, embed_dim]")
        if memory.shape != chunk.shape:
            raise ValueError("memory and chunk must have identical shapes")
        batch, length, dim = memory.shape
        if (length, dim) != (self.slots, self.embed_dim):
            raise ValueError(
                f"expected [B, {self.slots}, {self.embed_dim}], got {tuple(memory.shape)}"
            )
        if memory_mask.shape != (batch, length) or chunk_mask.shape != (batch, length):
            raise ValueError("memory_mask and chunk_mask must have shape [B, slots]")
        memory_mask = memory_mask.to(device=memory.device, dtype=torch.bool)
        chunk_mask = chunk_mask.to(device=memory.device, dtype=torch.bool)
        memory_lengths = memory_mask.sum(dim=1)
        chunk_lengths = chunk_mask.sum(dim=1)
        positions = torch.arange(length, device=memory.device).unsqueeze(0)
        expected_memory_mask = positions < memory_lengths.unsqueeze(1)
        expected_chunk_mask = positions < chunk_lengths.unsqueeze(1)
        if not torch.equal(memory_mask, expected_memory_mask) or not torch.equal(chunk_mask, expected_chunk_mask):
            raise ValueError("memory_mask and chunk_mask must be right-padded prefixes")
        if torch.any(memory_lengths == 0) or torch.any(chunk_lengths == 0):
            raise ValueError("each example must contain non-empty memory and chunk")
        if torch.any(memory_lengths + chunk_lengths > self.max_stream_length):
            raise ValueError("packed stream exceeds the configured maximum length")
        overflow_rows = memory_lengths + chunk_lengths > self.slots
        has_overflow = bool(overflow_rows.any().item())
        if has_overflow and not self.allow_untrained_overflow:
            raise RuntimeError(
                "overflow compression is an untrained research path; "
                "pass allow_untrained_overflow=True only for explicit training or diagnostics"
            )
        if tracking is None:
            # A zero vector is invariant under every Householder reflection.
            # Seed the CDLM tracking channel with a fixed unit vector so the
            # input-dependent, order-sensitive transitions have state to act on.
            tracking = self.tracking_initial.to(
                device=memory.device, dtype=torch.float32
            ).unsqueeze(0).expand(batch, -1)
        elif tracking.shape != (batch, self.tracking_dim):
            raise ValueError("tracking must have shape [B, tracking_dim]")

        raw_stream, stream, active, total_lengths = self._pack_stream(
            memory, chunk, memory_mask, chunk_mask
        )
        stream = stream.float()
        previous = torch.cat(
            (torch.zeros_like(stream[:, :1]), stream[:, :-1]), dim=1
        )
        clock = self.clock_table.to(device=memory.device).unsqueeze(0).expand(batch, -1, -1)

        # Separate order-sensitive Householder tracking channel.
        tracking_state = tracking.float()
        directions = F.normalize(F.linear(stream, self.tracking_axis), dim=-1, eps=1e-6)
        strengths = 2.0 * torch.sigmoid(self.tracking_strength(stream).float())
        for step in range(self.max_stream_length):
            valid_step = active[:, step].unsqueeze(-1)
            direction = directions[:, step]
            projection = (direction * tracking_state).sum(dim=-1, keepdim=True)
            candidate = tracking_state - strengths[:, step] * direction * projection
            tracking_state = torch.where(valid_step, candidate, tracking_state)

        copy_base = raw_stream[:, : self.slots].masked_fill(
            ~output_mask.unsqueeze(-1), 0.0
        )
        if not has_overflow:
            # Do not even execute the trainable associative reader on Stage A.
            return SRMMergeOutput(copy_base, output_mask, tracking_state)

        # Fixed content/time writes into an associative memory.
        key_raw = (
            F.linear(stream, self.key_input)
            + F.linear(previous, self.key_previous)
            + F.linear(clock, self.key_clock)
        )
        keys = F.normalize(key_raw, dim=-1, eps=1e-6)
        values = F.linear(stream, self.value_input) + F.linear(previous, self.value_previous)

        retention_logits = self.retention(stream).float().clamp(min=-10.0, max=3.0)
        retention = torch.exp(-torch.exp(retention_logits))
        active_float = active.unsqueeze(-1).to(retention.dtype)
        retention = torch.where(active.unsqueeze(-1), retention, torch.ones_like(retention))
        cumulative_log_retention = torch.cumsum(
            torch.log(retention.clamp_min(1e-8)), dim=1
        )
        final_log_retention = cumulative_log_retention[:, -1:, :]
        future_decay = torch.exp(final_log_retention - cumulative_log_retention)
        key_weights = keys * future_decay * active_float
        associative_memory = torch.einsum("btk,btv->bkv", key_weights, values)

        # The SRM reader produces a proposal, not the entire output by default.
        # Slot/time queries let it reason over the full ordered stream.
        output_clock = self.clock_table[: self.slots].to(device=memory.device)
        output_clock = output_clock.unsqueeze(0).expand(batch, -1, -1)
        query_seed = self.output_queries.expand(batch, -1, -1)
        queries = self.query_input(query_seed) + self.query_clock(output_clock)
        retrieved = torch.einsum("btk,bkv->btv", queries.float(), associative_memory)
        tracking_features = tracking_state.unsqueeze(1).expand(-1, self.slots, -1)
        proposal = self.readout(torch.cat(
            (retrieved.to(query_seed.dtype), tracking_features.to(query_seed.dtype), query_seed),
            dim=-1,
        ))
        proposal = self.readout_norm(proposal)

        output_positions = torch.arange(self.slots, device=memory.device).unsqueeze(0)
        stored_lengths = total_lengths.clamp(max=self.slots)
        output_mask = output_positions < stored_lengths.unsqueeze(1)
        normalized = self.self_attention_norm(proposal)
        attended, _ = self.self_attention(
            normalized, normalized, normalized,
            key_padding_mask=~output_mask, need_weights=False,
        )
        proposal = proposal + self.dropout(attended)
        proposal = proposal + self.ffn(self.ffn_norm(proposal))

        # Hard routing between two distinct contracts:
        #   * fits: exact ordered copy, independent of all learned parameters;
        #   * overflow: learned fixed-budget associative compression.
        overflow = overflow_rows.view(batch, 1, 1)
        output = torch.where(overflow, proposal, copy_base)
        output = output.masked_fill(~output_mask.unsqueeze(-1), 0.0)
        return SRMMergeOutput(output, output_mask, tracking_state)
