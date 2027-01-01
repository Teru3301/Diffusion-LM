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



def test_finalize_cascade_layers_deduplicates_and_uses_aggregate_rms() -> None:
    from scripts.diagnose_ncm_l1_cascade import finalize_cascade_layers

    stats = {
        "down.00.Conv1d": ActivationStats(width=2),
        "down.01.GroupNorm": ActivationStats(width=2),
    }
    stats["down.00.Conv1d"].add(torch.tensor([[3.0, 4.0]]))
    stats["down.00.Conv1d"].add(torch.tensor([[0.0, 4.0]]))
    stats["down.01.GroupNorm"].add(torch.tensor([[1.0, 1.0], [-1.0, -1.0]]))
    layers = [
        {"name": "down.00.Conv1d", "module": "Conv1d", "output_rms": 99.0},
        {"name": "down.01.GroupNorm", "module": "GroupNorm", "output_rms": 98.0},
        {"name": "down.00.Conv1d", "module": "Conv1d", "output_rms": 97.0},
    ]

    result = finalize_cascade_layers(layers, stats, input_rms=1.0)

    assert [item["name"] for item in result] == [
        "down.00.Conv1d",
        "down.01.GroupNorm",
    ]
    assert result[0]["output_rms"] == pytest.approx((41.0 / 4.0) ** 0.5)
    assert result[0]["input_rms"] == pytest.approx(1.0)
    assert result[0]["rms_gain"] == pytest.approx((41.0 / 4.0) ** 0.5)
    assert result[1]["input_rms"] == pytest.approx(result[0]["output_rms"])
    assert result[1]["output_rms"] == pytest.approx(1.0)
