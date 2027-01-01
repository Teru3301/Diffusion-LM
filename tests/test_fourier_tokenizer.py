import pytest
import torch
import torch.nn.functional as F

from cdlm.ncm_tokenizer.config import NCMTokenizerConfig
from cdlm.ncm_tokenizer.fourier import (
    FOURIER_MODES, FourierTokenizer, RealFourierTransform, real_fourier_basis,
)


@pytest.mark.parametrize("length", [1, 2, 5, 8, 15, 16])
def test_real_fourier_basis_is_orthonormal(length):
    basis = real_fourier_basis(length).double()
    torch.testing.assert_close(
        basis @ basis.T, torch.eye(length, dtype=torch.float64),
        atol=1e-6, rtol=1e-6,
    )


@pytest.mark.parametrize("mode", FOURIER_MODES)
def test_fourier_transform_matches_explicit_real_basis(mode):
    transform = RealFourierTransform(8, 16, mode)
    values = torch.randn(2, 8, 16)
    expected = values
    if mode in ("sequence", "both"):
        expected = torch.einsum("ij,bjd->bid", real_fourier_basis(8), expected)
    if mode in ("channels", "both"):
        expected = torch.einsum("btd,kd->btk", expected, real_fourier_basis(16))
    torch.testing.assert_close(transform(values), expected, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("mode", FOURIER_MODES)
def test_fourier_transform_round_trip(mode):
    transform = RealFourierTransform(8, 16, mode)
    values = torch.randn(3, 8, 16)
    restored = transform.inverse(transform(values))
    torch.testing.assert_close(restored, values, atol=2e-6, rtol=2e-6)


def tiny_config():
    return NCMTokenizerConfig(
        vocab_size=41, context_length=8, embed_dim=16, n_heads=4,
        encoder_layers=1, decoder_layers=1, mlp_ratio=2.0, dropout=0.0,
        levels=(1, 2, 4, 8), codebook_sizes=(8, 8, 8, 8),
        ema_decay=0.9, restart_threshold=0.0, pad_token_id=0,
    )


@pytest.mark.parametrize("mode", FOURIER_MODES)
def test_fourier_tokenizer_forward_backward_and_codes(mode):
    torch.manual_seed(7)
    model = FourierTokenizer(tiny_config(), mode=mode, num_subspaces=4, codebook_size=8)
    ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9], [4, 5, 6, 7, 8, 0, 0, 0]])
    mask = ids.ne(0)
    output = model(ids, mask)
    assert output.logits.shape == (2, 8, 41)
    assert output.indices.shape == (2, 8, 4)
    assert torch.isfinite(output.logits).all()
    assert torch.isfinite(output.commitment_loss)
    loss = F.cross_entropy(output.logits.reshape(-1, 41), ids.reshape(-1), ignore_index=0)
    (loss + output.commitment_loss).backward()
    assert model.encoder.token_embedding.weight.grad is not None
    assert torch.isfinite(model.encoder.token_embedding.weight.grad).all()
    model.eval()
    with torch.no_grad():
        encoded = model.encode(ids, mask)
        direct = model(ids, mask)
        decoded = model.decode(encoded, mask)
    assert torch.equal(encoded, direct.indices)
    torch.testing.assert_close(decoded, direct.logits, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("mode", FOURIER_MODES)
def test_coefficient_mask_matches_transform_support(mode):
    model = FourierTokenizer(tiny_config(), mode=mode, num_subspaces=4, codebook_size=8)
    attention = torch.tensor([[True, True, True, False, False, False, False, False]])
    mask = model.coefficient_valid_mask(attention)
    if mode == "channels":
        assert torch.equal(mask, attention)
    else:
        assert bool(mask.all())


def test_empty_sample_is_excluded_from_frequency_codebook_updates():
    model = FourierTokenizer(tiny_config(), mode="sequence", num_subspaces=4, codebook_size=8)
    ids = torch.zeros((2, 8), dtype=torch.long)
    ids[0, :3] = torch.tensor([2, 3, 4])
    output = model(ids, ids.ne(0))
    assert bool(output.coefficient_mask[0].all())
    assert not bool(output.coefficient_mask[1].any())
    assert torch.isfinite(output.logits).all()


def test_fourier_encode_latents_matches_forward_without_decoder_dependency():
    model = FourierTokenizer(tiny_config(), mode="channels", num_subspaces=4, codebook_size=8).eval()
    ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9], [4, 5, 6, 7, 8, 0, 0, 0]])
    mask = ids.ne(0)
    with torch.no_grad():
        direct = model(ids, mask)
        indices, latents = model.encode_latents(ids, mask)
    assert torch.equal(indices, direct.indices)
    torch.testing.assert_close(latents, direct.z_hat, atol=1e-6, rtol=1e-6)


def test_fourier_quantize_latents_has_straight_through_gradient_without_ema_updates():
    model = FourierTokenizer(tiny_config(), mode="channels", num_subspaces=4, codebook_size=8).eval()
    latents = torch.randn(2, 8, 16, requires_grad=True)
    mask = torch.tensor([[True, True, True, True, True, True, True, True],
                         [True, True, True, True, True, False, False, False]])
    codebook_before = [
        (book.embedding.clone(), book.ema_count.clone(), book.ema_sum.clone())
        for book in model.quantizer.codebooks
    ]
    quantized, indices, commitment = model.quantize_latents(latents, mask)
    (quantized.square().mean() + commitment).backward()
    assert indices.shape == (2, 8, 4)
    assert torch.isfinite(latents.grad).all()
    for before, book in zip(codebook_before, model.quantizer.codebooks):
        torch.testing.assert_close(before[0], book.embedding)
        torch.testing.assert_close(before[1], book.ema_count)
        torch.testing.assert_close(before[2], book.ema_sum)
