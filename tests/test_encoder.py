import pytest
import torch

from cdlm.encoder import EncoderConfig, ResidualNCMEncoder, diagnostic_reconstruction_loss


def tiny_config() -> EncoderConfig:
    return EncoderConfig(
        vocab_size=97,
        d_model=32,
        n_heads=4,
        input_layers=1,
        level_layers=1,
        diagnostic_layers=1,
        dim_feedforward=64,
        max_seq_len=24,
        latent_counts=(2, 4, 8),
        dropout=0.0,
        pad_token_id=0,
    )


def test_learned_attention_queries_are_normalized() -> None:
    model = ResidualNCMEncoder(tiny_config())
    for level in model.levels:
        read_queries = level.read_query_norm(level.latent_queries)
        write_queries = level.write_query_norm(level.write_queries)

        read_std = read_queries.std(dim=-1, unbiased=False)
        write_std = write_queries.std(dim=-1, unbiased=False)

        # LayerNorm's default epsilon is significant for queries initialized
        # at std=0.02, so the normalized standard deviation is close to, but
        # not mathematically exactly, one.
        torch.testing.assert_close(read_std, torch.ones_like(read_std), atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(write_std, torch.ones_like(write_std), atol=5e-2, rtol=5e-2)


def test_fixed_budget_and_prefix_shapes() -> None:
    model = ResidualNCMEncoder(tiny_config())
    input_ids = torch.tensor([[2, 3, 4, 5, 0], [7, 8, 9, 0, 0]])
    mask = input_ids.ne(0)

    output = model(input_ids, mask)

    assert output.num_levels == 3
    assert [level.size(1) for level in output.latents] == [2, 4, 8]
    assert output.packed_latents.shape == (2, 14, 32)
    assert output.total_latent_budget == 14
    assert [logits.shape for logits in output.diagnostic_logits] == [
        (2, 5, 97), (2, 5, 97), (2, 5, 97)
    ]


def test_residual_decomposition_is_consistent() -> None:
    model = ResidualNCMEncoder(tiny_config()).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    output = model(ids)
    reconstructed_initial = output.final_residual + output.cumulative_representations[-1]
    torch.testing.assert_close(reconstructed_initial, output.initial_features)


def test_prefix_cutoff_returns_only_requested_levels() -> None:
    model = ResidualNCMEncoder(tiny_config())
    ids = torch.tensor([[1, 2, 3]])
    output = model(ids, num_levels=2)
    assert output.num_levels == 2
    assert output.packed_latents.size(1) == 2 + 4


def test_diagnostic_loss_and_gradients() -> None:
    model = ResidualNCMEncoder(tiny_config())
    ids = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    mask = ids.ne(0)
    output = model(ids, mask)
    losses = diagnostic_reconstruction_loss(output, ids, mask)

    assert len(losses.per_level) == 3
    assert torch.isfinite(losses.total)
    losses.total.backward()
    assert model.levels[0].latent_queries.grad is not None
    assert model.levels[-1].write_queries.grad is not None
    assert model.token_embedding.weight.grad is not None


def test_variable_lengths_keep_the_same_latent_budget() -> None:
    model = ResidualNCMEncoder(tiny_config()).eval()
    short = model(torch.tensor([[1, 2, 3]]))
    long = model(torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]]))
    assert short.packed_latents.shape == long.packed_latents.shape == (1, 14, 32)


def test_invalid_inputs_fail_early() -> None:
    model = ResidualNCMEncoder(tiny_config())
    with pytest.raises(ValueError, match="max_seq_len"):
        model(torch.ones((1, 25), dtype=torch.long))
    all_padding = model(torch.zeros((1, 4), dtype=torch.long))
    assert all(torch.isfinite(logits).all() for logits in all_padding.diagnostic_logits)
    with pytest.raises(ValueError, match="num_levels"):
        model(torch.ones((1, 4), dtype=torch.long), num_levels=4)


def test_config_rejects_non_increasing_levels() -> None:
    with pytest.raises(ValueError, match="must increase"):
        EncoderConfig(latent_counts=(4, 4, 8))



def test_feature_reconstruction_loss_is_optional_and_weighted() -> None:
    model = ResidualNCMEncoder(tiny_config())
    ids = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    mask = ids.ne(0)
    output = model(ids, mask)

    baseline = diagnostic_reconstruction_loss(output, ids, mask)
    regularized = diagnostic_reconstruction_loss(
        output, ids, mask, feature_loss_weight=0.25
    )

    torch.testing.assert_close(baseline.total, baseline.cross_entropy)
    torch.testing.assert_close(
        regularized.total,
        regularized.cross_entropy + 0.25 * regularized.feature_reconstruction,
    )
    assert len(regularized.feature_per_level) == len(output.cumulative_representations)
    assert torch.isfinite(regularized.feature_reconstruction)
    assert regularized.feature_reconstruction >= 0

    regularized.total.backward()
    assert model.levels[0].write_queries.grad is not None
    assert model.levels[-1].delta_scale.grad is not None


def test_feature_reconstruction_loss_rejects_negative_weight() -> None:
    model = ResidualNCMEncoder(tiny_config())
    ids = torch.tensor([[1, 2, 3]])
    output = model(ids)

    with pytest.raises(ValueError, match="finite and non-negative"):
        diagnostic_reconstruction_loss(output, ids, feature_loss_weight=-0.1)



def test_feature_reconstruction_can_supervise_only_final_prefix() -> None:
    model = ResidualNCMEncoder(tiny_config())
    ids = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    mask = ids.ne(0)
    output = model(ids, mask)

    all_prefixes = diagnostic_reconstruction_loss(
        output, ids, mask, feature_loss_weight=0.2, feature_loss_scope="all"
    )
    final_only = diagnostic_reconstruction_loss(
        output, ids, mask, feature_loss_weight=0.2, feature_loss_scope="final"
    )

    torch.testing.assert_close(
        final_only.feature_reconstruction, final_only.feature_per_level[-1]
    )
    torch.testing.assert_close(
        final_only.total,
        final_only.cross_entropy + 0.2 * final_only.feature_per_level[-1],
    )
    torch.testing.assert_close(all_prefixes.cross_entropy, final_only.cross_entropy)
    assert len(final_only.feature_per_level) == 3


def test_feature_reconstruction_rejects_unknown_scope() -> None:
    model = ResidualNCMEncoder(tiny_config())
    ids = torch.tensor([[1, 2, 3]])
    output = model(ids)

    with pytest.raises(ValueError, match="feature_loss_scope"):
        diagnostic_reconstruction_loss(output, ids, feature_loss_scope="middle")
