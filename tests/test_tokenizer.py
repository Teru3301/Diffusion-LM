import torch

from diffusion_lm.config import ModelConfig, RVQConfig
from diffusion_lm.models import MultiscaleRVQTokenizer


def small_model() -> MultiscaleRVQTokenizer:
    torch.manual_seed(0)
    mcfg = ModelConfig(
        vocab_size=128, d_model=64, n_heads=4,
        encoder_layers=2, decoder_layers=2,
        levels=[4, 8, 16], num_codes=32,
    )
    return MultiscaleRVQTokenizer(mcfg, RVQConfig(restart_every=0))


def test_forward_backward():
    model = small_model()
    ids = torch.randint(4, 128, (2, 16))
    model.train()
    out = model(ids)
    assert out["logits"].shape == (2, 16, 128)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in grads)


def test_nested_dropout_all_levels():
    model = small_model()
    ids = torch.randint(4, 128, (2, 16))
    model.eval()
    for cutoff in (1, 2, 3):
        out = model(ids, cutoff=cutoff)
        assert out["cutoff"] == cutoff
        assert out["logits"].shape == (2, 16, 128)
        assert torch.isfinite(out["ce"])


def test_encode_decode_roundtrip_shapes():
    model = small_model()
    ids = torch.randint(4, 128, (2, 16))
    model.eval()
    codes = model.encode(ids)
    assert [c.shape for c in codes] == [(2, 4), (2, 8), (2, 16)]
    assert all(c.dtype == torch.long for c in codes)
    for upto in (1, 2, 3):
        rec = model.decode(codes, upto_level=upto)
        assert rec.shape == (2, 16)
        assert rec.min() >= 0 and rec.max() < 128


def test_eval_deterministic():
    model = small_model()
    ids = torch.randint(4, 128, (2, 16))
    model.eval()
    a = model(ids)["logits"]
    b = model(ids)["logits"]
    assert torch.equal(a, b)


def test_wrong_seq_len_raises():
    model = small_model()
    try:
        model(torch.randint(4, 128, (2, 15)))
        assert False, "ожидалась ошибка длины"
    except ValueError:
        pass
