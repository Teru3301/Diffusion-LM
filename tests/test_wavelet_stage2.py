import torch

from cdlm.ncm_tokenizer.config import NCMTokenizerConfig
from cdlm.ncm_tokenizer.wavelet import (
    HaarWaveletTransform,
    WaveletQuantizedAutoencoder,
)

from scripts.train_wavelet_stage2 import combine_stage2_losses, parse_args
from scripts.probe_frozen_wavelet import (
    code_usage_metrics,
    parse_args as parse_probe_args,
)


def test_haar_round_trip_is_exact_for_multiple_levels():
    torch.manual_seed(7)
    values = torch.randn(3, 32, 8)
    transform = HaarWaveletTransform(levels=3)
    coefficients, masks = transform.analyze(values)
    reconstructed = transform.synthesize(coefficients)

    assert len(coefficients) == 4
    assert [band.shape[1] for band in coefficients] == [4, 4, 8, 16]
    assert all(mask.all() for mask in masks)
    torch.testing.assert_close(reconstructed, values, atol=2e-6, rtol=2e-6)


def test_haar_transform_preserves_squared_energy():
    torch.manual_seed(11)
    values = torch.randn(2, 64, 12)
    coefficients, _ = HaarWaveletTransform(3).analyze(values)
    input_energy = values.square().sum()
    coefficient_energy = sum(band.square().sum() for band in coefficients)
    torch.testing.assert_close(coefficient_energy, input_energy, atol=1e-4, rtol=1e-6)


def test_coarse_to_fine_prefixes_have_full_sequence_shape():
    values = torch.randn(2, 32, 8)
    transform = HaarWaveletTransform(3)
    coefficients, _ = transform.analyze(values)

    prefixes = [
        transform.synthesize(coefficients, num_bands=depth)
        for depth in range(1, transform.num_bands + 1)
    ]
    assert all(prefix.shape == values.shape for prefix in prefixes)
    torch.testing.assert_close(prefixes[-1], values, atol=2e-6, rtol=2e-6)
    assert not torch.equal(prefixes[0], prefixes[-1])


def test_wavelet_masks_propagate_validity_by_receptive_pair():
    values = torch.ones(1, 8, 2)
    valid = torch.tensor([[True, True, True, False, False, False, False, False]])
    coefficients, masks = HaarWaveletTransform(2).analyze(values, valid)

    assert [tuple(mask.shape) for mask in masks] == [(1, 2), (1, 2), (1, 4)]
    assert masks[0].tolist() == [[True, False]]
    assert masks[1].tolist() == [[True, False]]
    assert masks[2].tolist() == [[True, True, False, False]]
    assert [tuple(x.shape) for x in coefficients] == [(1, 2, 2), (1, 2, 2), (1, 4, 2)]


def tiny_config():
    return NCMTokenizerConfig(
        vocab_size=32,
        context_length=16,
        embed_dim=16,
        n_heads=4,
        encoder_layers=0,
        decoder_layers=1,
        dropout=0.0,
        codebook_sizes=(16, 16),
        levels=(1, 16),
        commitment_cost=0.25,
        ema_decay=0.9,
        restart_threshold=0.0,
        pre_quant_groupnorm=8,
        pad_token_id=0,
    )


def test_wavelet_autoencoder_forward_backward_and_band_indices():
    torch.manual_seed(3)
    config = tiny_config()
    model = WaveletQuantizedAutoencoder(
        config, wavelet_levels=2, codebook_size=16
    )
    model.train()
    tokens = torch.randint(1, config.vocab_size, (2, config.context_length))
    tokens[1, -4:] = 0
    mask = tokens.ne(0)

    output = model(tokens, mask, selected_bands=2)
    loss = torch.nn.functional.cross_entropy(
        output.logits.reshape(-1, config.vocab_size),
        tokens.reshape(-1),
        ignore_index=0,
    ) + output.commitment_loss
    loss.backward()

    assert len(output.band_indices) == 3
    assert [ids.shape[1] for ids in output.band_indices] == [4, 4, 8]
    assert output.z_hat_st.shape == (2, 16, 16)
    assert torch.isfinite(loss)
    assert model.encoder.token_embedding.weight.grad is not None
    assert model.decoder.output_projection.weight.grad is not None


def test_wavelet_codebooks_do_not_update_in_eval_and_prefix_decode_works():
    torch.manual_seed(4)
    config = tiny_config()
    model = WaveletQuantizedAutoencoder(
        config, wavelet_levels=2, codebook_size=16
    )
    model.eval()
    tokens = torch.randint(1, config.vocab_size, (2, config.context_length))
    tokens[:, -3:] = 0
    mask = tokens.ne(0)

    before = [book.ema_count.clone() for book in model.codebooks]
    output = model(tokens, mask)
    prefixes = model.decode_prefixes(output.band_indices, mask)
    after = [book.ema_count.clone() for book in model.codebooks]

    assert len(prefixes) == 3
    assert all(logits.shape == (2, 16, config.vocab_size) for logits in prefixes)
    assert all(torch.equal(old, new) for old, new in zip(before, after))


def test_wavelet_transform_rejects_non_divisible_sequence_length():
    transform = HaarWaveletTransform(3)
    try:
        transform.analyze(torch.randn(1, 30, 4))
    except ValueError as exc:
        assert "divisible" in str(exc)
    else:
        raise AssertionError("expected a divisibility error")



def test_stage2_schedule_defaults_to_requested_training_steps():
    args = parse_args(["--steps", "12345"])
    assert args.schedule_steps == 12345

    explicit = parse_args(
        ["--steps", "12345", "--schedule-steps", "50000"]
    )
    assert explicit.schedule_steps == 50000


def test_stage2_loss_applies_commitment_cost_and_preserves_gradients():
    reconstruction = torch.tensor(2.0, requires_grad=True)
    commitment = torch.tensor(4.0, requires_grad=True)
    gaussian = torch.tensor(3.0, requires_grad=True)

    loss = combine_stage2_losses(
        reconstruction,
        commitment,
        gaussian,
        commitment_cost=0.25,
        gaussian_weight=0.1,
    )
    torch.testing.assert_close(loss, torch.tensor(3.3))
    loss.backward()

    torch.testing.assert_close(reconstruction.grad, torch.tensor(1.0))
    torch.testing.assert_close(commitment.grad, torch.tensor(0.25))
    torch.testing.assert_close(gaussian.grad, torch.tensor(0.1))



def test_frozen_wavelet_probe_uses_quick_calibration_defaults():
    args = parse_probe_args([])
    assert args.codebook_size == 1024
    assert args.kmeans_init_batches == 128
    assert args.kmeans_max_vectors == 2048
    assert args.eval_batches == 32


def test_frozen_wavelet_probe_code_usage_metrics():
    counts = torch.tensor([3, 0, 1, 0], dtype=torch.long)
    metrics = code_usage_metrics(counts, codebook_size=4)

    assert metrics["used"] == 2.0
    assert metrics["utilization"] == 0.5
    assert 1.75 < metrics["perplexity"] < 1.76
