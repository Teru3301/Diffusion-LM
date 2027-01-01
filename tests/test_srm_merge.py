import pytest
import torch

from cdlm.merge.srm import StreamingRecurrentMemoryMerge


def tiny_merge():
    return StreamingRecurrentMemoryMerge(
        embed_dim=32,
        slots=8,
        key_dim=8,
        value_dim=16,
        tracking_dim=8,
        clock_dim=16,
        num_heads=4,
        ffn_multiplier=2,
        dropout=0.0,
        random_seed=7,
    )


def test_srm_merge_returns_fixed_shape_and_contiguous_mask():
    torch.manual_seed(11)
    model = tiny_merge()
    memory = torch.randn(2, 8, 32)
    chunk = torch.randn(2, 8, 32)
    memory_mask = torch.tensor([
        [True, True, True, True, False, False, False, False],
        [True, True, True, True, True, True, False, False],
    ])
    chunk_mask = torch.tensor([
        [True, True, True, False, False, False, False, False],
        [True, True, False, False, False, False, False, False],
    ])

    result = model(memory, chunk, memory_mask, chunk_mask)

    assert result.memory.shape == (2, 8, 32)
    assert result.valid_mask.shape == (2, 8)
    assert result.tracking.shape == (2, 8)
    assert torch.equal(
        result.valid_mask,
        torch.tensor([
            [True, True, True, True, True, True, True, False],
            [True, True, True, True, True, True, True, True],
        ]),
    )
    assert torch.isfinite(result.memory).all()
    assert torch.isfinite(result.tracking).all()
    assert torch.count_nonzero(result.memory[0, 7]) == 0


def test_srm_merge_is_order_sensitive():
    torch.manual_seed(12)
    model = tiny_merge().eval()
    memory = torch.randn(1, 8, 32)
    chunk = torch.randn(1, 8, 32)
    mask_a = torch.tensor([[True, True, True, True, False, False, False, False]])
    mask_b = torch.tensor([[True, True, True, False, False, False, False, False]])

    forward = model(memory, chunk, mask_a, mask_b)
    reverse = model(chunk, memory, mask_b, mask_a)

    assert not torch.allclose(forward.memory, reverse.memory, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(forward.tracking, reverse.tracking, atol=1e-5, rtol=1e-5)


def test_srm_merge_backward_reaches_trainable_reader_and_retention():
    torch.manual_seed(13)
    model = tiny_merge()
    memory = torch.randn(2, 8, 32)
    chunk = torch.randn(2, 8, 32)
    mask = torch.tensor([[True, True, True, True, False, False, False, False]] * 2)

    result = model(memory, chunk, mask, mask)
    loss = result.memory.square().mean() + result.tracking.square().mean()
    loss.backward()

    assert model.query_input.weight.grad is not None
    assert torch.isfinite(model.query_input.weight.grad).all()
    assert model.retention.weight.grad is not None
    assert torch.isfinite(model.retention.weight.grad).all()
    assert model.tracking_strength.weight.grad is not None
    assert torch.isfinite(model.tracking_strength.weight.grad).all()
    assert not any(name == "key_input" for name, _ in model.named_parameters())


def test_srm_merge_rejects_empty_inputs():
    model = tiny_merge()
    memory = torch.randn(1, 8, 32)
    chunk = torch.randn(1, 8, 32)
    memory_mask = torch.zeros(1, 8, dtype=torch.bool)
    chunk_mask = torch.ones(1, 8, dtype=torch.bool)
    with pytest.raises(ValueError, match="non-empty"):
        model(memory, chunk, memory_mask, chunk_mask)


def test_srm_merge_rejects_non_prefix_masks():
    model = tiny_merge()
    memory = torch.randn(1, 8, 32)
    chunk = torch.randn(1, 8, 32)
    memory_mask = torch.tensor([[True, False, True, False, False, False, False, False]])
    chunk_mask = torch.tensor([[True, True, False, False, False, False, False, False]])
    with pytest.raises(ValueError, match="right-padded prefixes"):
        model(memory, chunk, memory_mask, chunk_mask)
