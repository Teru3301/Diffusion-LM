"""Diagnostic objectives for evaluating residual encoder prefixes."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .model import EncoderOutput


@dataclass
class DiagnosticLoss:
    total: Tensor
    per_level: tuple[Tensor, ...]


def diagnostic_reconstruction_loss(
    output: EncoderOutput,
    target_ids: Tensor,
    attention_mask: Tensor | None = None,
    level_weights: tuple[float, ...] | None = None,
) -> DiagnosticLoss:
    """Compute token reconstruction CE independently for every returned prefix.

    The returned scalar is a weighted mean of per-prefix losses. By default,
    every evaluated prefix contributes equally. This is a diagnostic training
    objective for the encoder prototype, not the final diffusion objective.
    """
    if target_ids.ndim != 2:
        raise ValueError("target_ids must have shape [batch, length]")
    if not output.diagnostic_logits:
        raise ValueError("encoder output contains no diagnostic prefixes")
    if any(logits.shape[:2] != target_ids.shape for logits in output.diagnostic_logits):
        raise ValueError("target_ids shape must match every diagnostic logits prefix")

    if attention_mask is None:
        valid = torch.ones_like(target_ids, dtype=torch.bool)
    else:
        if attention_mask.shape != target_ids.shape:
            raise ValueError("attention_mask must have the same shape as target_ids")
        valid = attention_mask.to(device=target_ids.device, dtype=torch.bool)
    if level_weights is None:
        weights = [1.0] * len(output.diagnostic_logits)
    else:
        if len(level_weights) != len(output.diagnostic_logits):
            raise ValueError("level_weights length must match the number of returned prefixes")
        if any(weight < 0 for weight in level_weights) or sum(level_weights) <= 0:
            raise ValueError("level_weights must be non-negative with a positive sum")
        weights = list(level_weights)

    per_level = []
    for logits in output.diagnostic_logits:
        token_losses = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target_ids.reshape(-1),
            reduction="none",
        ).view_as(target_ids)
        weights_mask = valid.to(dtype=token_losses.dtype)
        per_level.append(
            (token_losses * weights_mask).sum() / weights_mask.sum().clamp_min(1.0)
        )

    normalizer = sum(weights)
    total = sum(loss * weight for loss, weight in zip(per_level, weights)) / normalizer
    return DiagnosticLoss(total=total, per_level=tuple(per_level))
