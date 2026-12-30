import pytest
import torch

from cdlm.ncm_tokenizer import MultiscaleResidualVectorQuantizer
from scripts.diagnose_ncm_residual_flow import (
    MetricAccumulator,
    collect_level_measurements,
)


def tiny_quantizer():
    return MultiscaleResidualVectorQuantizer(
        levels=(1, 2, 4, 8),
        codebook_sizes=(16, 16, 16, 16),
        embed_dim=4,
        commitment_cost=0.25,
        ema_decay=0.9,
        restart_threshold=0.0,
        quant_resi_ratio=0.5,
        fine_drop_prob=0.0,
    ).eval()


def test_residual_flow_tracks_actual_phi_contributions_and_prefix_identity():
    torch.manual_seed(7)
    quantizer = tiny_quantizer()
    features = torch.randn(3, 8, 4)
    attention_mask = torch.tensor(
        [
            [True, True, True, True, True, True, True, True],
            [True, True, True, True, False, False, False, False],
            [True, True, False, False, False, False, False, False],
        ]
    )

    measurements = collect_level_measurements(
        quantizer, features, attention_mask
    )
    with torch.inference_mode():
        reference = quantizer(features, valid_mask=attention_mask)

    cumulative = torch.zeros_like(features)
    for level_index, measurement in enumerate(measurements):
        cumulative = cumulative + measurement.contribution
        torch.testing.assert_close(
            measurement.residual_after,
            features - cumulative,
            atol=1e-6,
            rtol=1e-6,
        )
        torch.testing.assert_close(
            measurement.residual_after,
            features - reference.prefixes[level_index],
            atol=1e-6,
            rtol=1e-6,
        )
        torch.testing.assert_close(
            measurement.residual_after,
            measurement.residual_before - measurement.contribution,
            atol=1e-6,
            rtol=1e-6,
        )
        assert measurement.contribution[~attention_mask].count_nonzero() == 0
        assert torch.isfinite(measurement.quantization_error).all()


def test_residual_diagnostic_does_not_update_ema_codebooks():
    torch.manual_seed(11)
    quantizer = tiny_quantizer()
    before = [
        (book.embedding.clone(), book.ema_count.clone(), book.ema_sum.clone())
        for book in quantizer.codebooks
    ]
    features = torch.randn(2, 8, 4)
    mask = torch.tensor(
        [[True] * 8, [True, True, True, True, False, False, False, False]]
    )

    collect_level_measurements(quantizer, features, mask)

    for book, (embedding, ema_count, ema_sum) in zip(quantizer.codebooks, before):
        torch.testing.assert_close(book.embedding, embedding)
        torch.testing.assert_close(book.ema_count, ema_count)
        torch.testing.assert_close(book.ema_sum, ema_sum)


def test_energy_reduction_and_code_usage_are_consistent():
    torch.manual_seed(13)
    quantizer = tiny_quantizer()
    features = torch.randn(4, 8, 4)
    mask = torch.ones(4, 8, dtype=torch.bool)
    measurements = collect_level_measurements(quantizer, features, mask)
    first = measurements[0]

    accumulator = MetricAccumulator(
        embed_dim=4,
        codebook_size=16,
        rank_samples=64,
        collect_codes=True,
        collect_rank=True,
    )
    accumulator.update(
        first,
        mask,
        torch.ones(4, dtype=torch.bool),
    )
    result = accumulator.to_dict()

    before_sq = first.residual_before[mask].square().sum()
    after_sq = first.residual_after[mask].square().sum()
    expected_ratio = float((after_sq / before_sq).item())
    assert result["residual_energy_after_over_before"] == pytest.approx(
        expected_ratio, rel=1e-5, abs=1e-6
    )
    assert result["residual_energy_reduction_fraction"] == pytest.approx(
        1.0 - expected_ratio, rel=1e-5, abs=1e-6
    )
    assert result["code_usage"]["assignments"] == int(first.level_valid.sum())
    assert 0.0 <= result["code_usage"]["perplexity"] <= 16.0
    assert result["downsampled_input_geometry"]["sample_count"] <= 64
    assert result["residual_reconstruction_invariant_max_abs"] < 1e-5
