"""Moment-based regularization and diagnostics for Gaussian latent shaping."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def _moment_statistics(
    mean: Tensor,
    covariance: Tensor,
    *,
    sample_count: int,
    preserve_scale: bool,
    eps: float,
    mean_weight: float = 1.0,
    variance_weight: float = 1.0,
    correlation_weight: float = 1.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Build differentiable moment losses from a mean and covariance matrix."""
    zero = mean.sum() * 0.0
    mean_loss = mean.square().mean()

    if sample_count < 2:
        total = mean_weight * mean_loss
        stats = {
            "moment_loss": total,
            "mean_loss": mean_loss,
            "mean_rms": mean_loss.sqrt(),
            "variance_mean": zero,
            "target_variance": zero,
            "variance_loss": zero,
            "correlation_loss": zero,
        }
        return total, stats

    variance = torch.diagonal(covariance).clamp_min(eps)
    if preserve_scale:
        # Keep each residual level's average energy while encouraging an
        # isotropic covariance. The target is level/batch specific.
        target_variance = variance.detach().mean().clamp_min(eps)
    else:
        target_variance = variance.new_tensor(1.0)

    variance_loss = (
        variance.log() - target_variance.log()
    ).square().mean()

    standard_deviation = variance.sqrt()
    denominator = (
        standard_deviation[:, None] * standard_deviation[None, :]
    ).clamp_min(eps)
    correlation = covariance / denominator
    width = covariance.shape[0]
    if width > 1:
        off_diagonal = ~torch.eye(
            width, device=covariance.device, dtype=torch.bool
        )
        correlation_loss = correlation[off_diagonal].square().mean()
    else:
        correlation_loss = zero

    total = (
        mean_weight * mean_loss
        + variance_weight * variance_loss
        + correlation_weight * correlation_loss
    )
    stats = {
        "moment_loss": total,
        "mean_loss": mean_loss,
        "mean_rms": mean_loss.sqrt(),
        "variance_mean": variance.mean(),
        "target_variance": target_variance,
        "variance_loss": variance_loss,
        "correlation_loss": correlation_loss,
    }
    return total, stats


def gaussian_moment_regularizer(
    vectors: Tensor,
    valid_mask: Tensor | None = None,
    *,
    preserve_scale: bool = False,
    eps: float = 1e-5,
    mean_weight: float = 1.0,
    variance_weight: float = 1.0,
    correlation_weight: float = 1.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Penalize nonzero mean, non-isotropic channel variance, and correlation.

    Args:
        vectors: Continuous latent vectors shaped [batch, length, dim].
        valid_mask: Optional [batch, length] boolean mask. Invalid/padded
            vectors are excluded from every statistic.
        preserve_scale: When true, use the batch's detached mean channel
            variance as the target. This keeps a residual level's overall
            energy while encouraging equal channel variances.
        eps: Positive lower bound for covariance-derived denominators.
        mean_weight: Independent coefficient for the zero-mean penalty.
        variance_weight: Independent coefficient for the per-channel
            variance penalty.
        correlation_weight: Independent coefficient for the off-diagonal
            correlation penalty. Set components to zero for controlled
            ablations (centering/variance, decorrelation, or combined).

    Returns:
        A scalar loss and differentiable scalar diagnostics. With
        preserve_scale=False, the target covariance is approximately I.
        With preserve_scale=True, the target covariance is approximately
        sigma_level**2 * I, where sigma_level is estimated per batch/level.

    This matches first and second moments; it does not guarantee a full
    multivariate Gaussian distribution.
    """
    if vectors.ndim != 3:
        raise ValueError("vectors must have shape [batch, length, dim]")
    if vectors.shape[-1] <= 0:
        raise ValueError("vectors must have a non-empty feature dimension")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    weights = (mean_weight, variance_weight, correlation_weight)
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("Gaussian moment weights must be finite and non-negative")
    if valid_mask is None:
        valid_mask = torch.ones(
            vectors.shape[:2], device=vectors.device, dtype=torch.bool
        )
    elif valid_mask.shape != vectors.shape[:2]:
        raise ValueError("valid_mask must have shape [batch, length]")
    else:
        valid_mask = valid_mask.to(device=vectors.device, dtype=torch.bool)

    # Disable an outer CUDA/CPU autocast context for covariance calculations.
    with torch.autocast(device_type=vectors.device.type, enabled=False):
        selected = vectors.float()[valid_mask]
        if selected.shape[0] == 0:
            zero = vectors.float().sum() * 0.0
            stats = {
                name: zero
                for name in (
                    "moment_loss",
                    "mean_loss",
                    "mean_rms",
                    "variance_mean",
                    "target_variance",
                    "variance_loss",
                    "correlation_loss",
                )
            }
            return zero, stats

        mean = selected.mean(dim=0)
        if selected.shape[0] < 2:
            covariance = selected.new_zeros(
                selected.shape[-1], selected.shape[-1]
            )
        else:
            centered = selected - mean
            covariance = centered.transpose(0, 1) @ centered
            covariance = covariance / (selected.shape[0] - 1)

        return _moment_statistics(
            mean,
            covariance,
            sample_count=selected.shape[0],
            preserve_scale=preserve_scale,
            eps=eps,
            mean_weight=mean_weight,
            variance_weight=variance_weight,
            correlation_weight=correlation_weight,
        )


class GaussianMomentAccumulator:
    """CPU float64 sufficient-statistic accumulator for validation streams."""

    def __init__(self, embed_dim: int) -> None:
        if embed_dim <= 0:
            raise ValueError("embed_dim must be positive")
        self.embed_dim = int(embed_dim)
        self.count = 0
        self._sum = torch.zeros(self.embed_dim, dtype=torch.float64)
        self._cross_sum = torch.zeros(
            self.embed_dim, self.embed_dim, dtype=torch.float64
        )

    @torch.no_grad()
    def update(
        self, vectors: Tensor, valid_mask: Tensor | None = None
    ) -> None:
        if vectors.ndim != 3 or vectors.shape[-1] != self.embed_dim:
            raise ValueError(
                f"vectors must have shape [batch, length, {self.embed_dim}]"
            )
        if valid_mask is None:
            valid_mask = torch.ones(
                vectors.shape[:2], device=vectors.device, dtype=torch.bool
            )
        elif valid_mask.shape != vectors.shape[:2]:
            raise ValueError("valid_mask must have shape [batch, length]")
        else:
            valid_mask = valid_mask.to(device=vectors.device, dtype=torch.bool)

        selected = vectors.detach().float()[valid_mask]
        if selected.shape[0] == 0:
            return
        selected = selected.to(device="cpu", dtype=torch.float64)
        self.count += int(selected.shape[0])
        self._sum += selected.sum(dim=0)
        self._cross_sum += selected.transpose(0, 1) @ selected

    @torch.no_grad()
    def compute(
        self, *, preserve_scale: bool = False, eps: float = 1e-5
    ) -> dict[str, float]:
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        if self.count == 0:
            return {
                "count": 0.0,
                "moment_loss": 0.0,
                "mean_loss": 0.0,
                "mean_rms": 0.0,
                "variance_mean": 0.0,
                "target_variance": 0.0,
                "variance_loss": 0.0,
                "correlation_loss": 0.0,
            }

        mean = self._sum / self.count
        if self.count < 2:
            covariance = torch.zeros(
                self.embed_dim, self.embed_dim, dtype=torch.float64
            )
        else:
            covariance = (
                self._cross_sum
                - self.count * torch.outer(mean, mean)
            ) / (self.count - 1)
            covariance = 0.5 * (covariance + covariance.transpose(0, 1))

        loss, stats = _moment_statistics(
            mean,
            covariance,
            sample_count=self.count,
            preserve_scale=preserve_scale,
            eps=eps,
        )
        result = {name: float(value.item()) for name, value in stats.items()}
        result["count"] = float(self.count)
        return result
