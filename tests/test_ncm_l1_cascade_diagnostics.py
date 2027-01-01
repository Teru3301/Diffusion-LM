import pytest
import torch

from scripts.diagnose_ncm_l1_cascade import ActivationStats, effective_rank


def test_effective_rank_is_bounded_by_embedding_dimension() -> None:
    torch.manual_seed(7)
    values = torch.randn(512, 16)

    rank = effective_rank(values)

    assert 13.0 < rank <= 16.0


def test_effective_rank_detects_one_dimensional_activations() -> None:
    scalar = torch.linspace(-2.0, 2.0, 128)
    values = scalar[:, None] * torch.tensor([[1.0, -2.0, 0.5, 3.0]])

    assert effective_rank(values) == pytest.approx(1.0, abs=1e-4)


def test_activation_stats_aggregates_rms_and_rank() -> None:
    stats = ActivationStats(width=2)
    stats.add(torch.tensor([[3.0, 4.0], [0.0, 0.0]]))

    result = stats.finalize()

    assert result["vectors"] == 2
    assert result["scalar_values"] == 4
    assert result["rms"] == pytest.approx(2.5)
    assert result["max_abs"] == pytest.approx(4.0)
    assert result["effective_rank_sampled"] == pytest.approx(1.0, abs=1e-4)
