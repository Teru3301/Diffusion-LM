import torch

from diffusion_lm.config import RVQConfig
from diffusion_lm.models.rvq import EMAVectorQuantizer, MultiscaleRVQ, upsample


def test_upsample():
    t = torch.randn(2, 4, 8)
    up = upsample(t, 16)
    assert up.shape == (2, 16, 8)
    assert torch.equal(up[:, 0], t[:, 0]) and torch.equal(up[:, 3], t[:, 0])
    assert torch.equal(upsample(t, 4), t)
    try:
        upsample(t, 7)
        assert False, "ожидалась ошибка кратности"
    except ValueError:
        pass


def test_ema_quantizer_shapes_and_ema():
    torch.manual_seed(0)
    vq = EMAVectorQuantizer(num_codes=32, dim=16, restart_every=0)
    x = torch.randn(2, 10, 16, requires_grad=True)
    vq.train()
    before = vq.embed.clone()
    q, idx, commit = vq(x)
    assert q.shape == x.shape and idx.shape == (2, 10)
    assert torch.isfinite(commit) and commit.item() >= 0
    assert not torch.equal(before, vq.embed), "EMA должна обновить кодовую книгу"
    q.sum().backward()
    assert x.grad is not None
    # straight-through: градиент проходит сквозь квантизацию как identity
    assert torch.allclose(x.grad, torch.ones_like(x), atol=1e-5)


def test_dead_code_restart():
    torch.manual_seed(0)
    vq = EMAVectorQuantizer(num_codes=64, dim=8, restart_every=1, restart_threshold=100.0)
    vq.train()
    x = torch.randn(2, 5, 8)
    before = vq.embed.clone()
    vq(x)
    assert not torch.equal(before, vq.embed), "мёртвые коды должны перезапускаться"


def test_multiscale_residual():
    torch.manual_seed(0)
    cfg = RVQConfig(restart_every=0)
    levels = [4, 8, 16]
    rvq = MultiscaleRVQ(levels, dim=16, num_codes=32, cfg=cfg)
    rvq.eval()
    zs = [torch.randn(2, n, 16) for n in levels]
    cums, codes, commit = rvq(zs)
    assert [c.shape[1] for c in cums] == levels
    assert [c.shape[1] for c in codes] == levels
    assert torch.isfinite(commit)
    # reconstruct из кодов совпадает с накопленной реконструкцией
    rec = rvq.reconstruct(codes, upto_level=3)
    assert torch.allclose(rec, cums[-1], atol=1e-5)
    rec2 = rvq.reconstruct(codes, upto_level=1)
    assert torch.allclose(rec2, cums[0], atol=1e-5)
