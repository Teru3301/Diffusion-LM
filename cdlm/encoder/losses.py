"""Diagnostic objectives for evaluating residual encoder prefixes."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from .model import EncoderOutput


@dataclass
class DiagnosticLoss:
    total: Tensor
    per_level: tuple[Tensor, ...]
    cross_entropy: Tensor
    feature_reconstruction: Tensor
    feature_per_level: tuple[Tensor, ...]


def diagnostic_reconstruction_loss(
    output: EncoderOutput,
    target_ids: Tensor,
    attention_mask: Tensor | None = None,
    level_weights: tuple[float, ...] | None = None,
    feature_loss_weight: float = 0.0,
    feature_loss_scope: str = "all",
) -> DiagnosticLoss:
    """Score each prefix with token CE and optional feature reconstruction.

    Feature reconstruction measures how closely each cumulative prefix
    reproduces the detached initial feature sequence. It is normalized by the
    valid-token energy of that target, so its scale is comparable across
    batches and feature magnitudes. Padding positions are excluded.

    feature_loss_scope selects either the mean over all cumulative prefixes
    or only the final prefix. The per-level errors are always returned for
    diagnostics. A zero feature_loss_weight preserves the original CE-only
    objective; this is not the final diffusion objective.
    """
    if target_ids.ndim != 2:
        raise ValueError("target_ids must have shape [batch, length]")
    if not output.diagnostic_logits:
        raise ValueError("encoder output contains no diagnostic prefixes")
    if len(output.cumulative_representations) != len(output.diagnostic_logits):
        raise ValueError("every diagnostic prefix must have a cumulative representation")
    if any(logits.shape[:2] != target_ids.shape for logits in output.diagnostic_logits):
        raise ValueError("target_ids shape must match every diagnostic logits prefix")
    if output.initial_features.shape[:2] != target_ids.shape:
        raise ValueError("initial feature shape must match target_ids batch and length")
    if not math.isfinite(feature_loss_weight) or feature_loss_weight < 0:
        raise ValueError("feature_loss_weight must be finite and non-negative")
    if feature_loss_scope not in ("all", "final"):
        raise ValueError("feature_loss_scope must be 'all' or 'final'")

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

    weights_mask = valid.to(dtype=torch.float32)
    per_level = []
    for logits in output.diagnostic_logits:
        token_losses = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target_ids.reshape(-1),
            reduction="none",
        ).view_as(target_ids)
        per_level.append(
            (token_losses * weights_mask).sum() / weights_mask.sum().clamp_min(1.0)
        )

    normalizer = sum(weights)
    cross_entropy = sum(
        loss * weight for loss, weight in zip(per_level, weights)
    ) / normalizer

    target_features = output.initial_features.detach().float()
    feature_mask = valid.unsqueeze(-1).to(dtype=target_features.dtype)
    target_energy = (target_features.square() * feature_mask).sum().clamp_min(1e-8)
    feature_per_level = []
    for representation in output.cumulative_representations:
        if representation.shape != output.initial_features.shape:
            raise ValueError("cumulative representations must match initial feature shape")
        squared_error = (representation.float() - target_features).square()
        feature_per_level.append(
            (squared_error * feature_mask).sum() / target_energy
        )

    if feature_loss_scope == "final":
        feature_reconstruction = feature_per_level[-1]
    else:
        feature_reconstruction = sum(
            loss * weight for loss, weight in zip(feature_per_level, weights)
        ) / normalizer
    total = cross_entropy + feature_loss_weight * feature_reconstruction

    return DiagnosticLoss(
        total=total,
        per_level=tuple(per_level),
        cross_entropy=cross_entropy,
        feature_reconstruction=feature_reconstruction,
        feature_per_level=tuple(feature_per_level),
    )
