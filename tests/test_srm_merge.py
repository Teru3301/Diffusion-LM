import pytest
import torch

from cdlm.merge.srm import StreamingRecurrentMemoryMerge


def tiny_merge(*, allow_untrained_overflow=False):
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
        allow_untrained_overflow=allow_untrained_overflow,
    )


def test_fit_path_is_exact_ordered_copy_and_ignores_learned_parameters():
    torch.manual_seed(11)
    model = tiny_merge().eval()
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

    # Arbitrary changes to compressor weights must never alter a stream that
    # already fits in the fixed memory budget.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(mean=0.0, std=0.2)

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
    expected = torch.zeros_like(memory)
    expected[0, :7] = torch.cat((memory[0, :4], chunk[0, :3]), dim=0)
    expected[1, :8] = torch.cat((memory[1, :6], chunk[1, :2]), dim=0)
    assert torch.equal(result.memory, expected)
    assert torch.isfinite(result.tracking).all()
    assert not hasattr(model, "update_projection")


def test_fit_path_has_no_gradient_to_overflow_compressor():
    torch.manual_seed(12)
    model = tiny_merge()
    memory = torch.randn(1, 8, 32, requires_grad=True)
    chunk = torch.randn(1, 8, 32, requires_grad=True)
    memory_mask = torch.tensor([[True, True, True, True, False, False, False, False]])
    chunk_mask = torch.tensor([[True, True, True, False, False, False, False, False]])

    result = model(memory, chunk, memory_mask, chunk_mask)
    result.memory.square().mean().backward()

    assert memory.grad is not None and memory.grad.abs().sum() > 0
    assert chunk.grad is not None and chunk.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.parameters())


def test_srm_merge_is_order_sensitive():
    torch.manual_seed(13)
    model = tiny_merge().eval()
    memory = torch.randn(1, 8, 32)
    chunk = torch.randn(1, 8, 32)
    mask_a = torch.tensor([[True, True, True, True, False, False, False, False]])
    mask_b = torch.tensor([[True, True, True, False, False, False, False, False]])

    forward = model(memory, chunk, mask_a, mask_b)
    reverse = model(chunk, memory, mask_b, mask_a)

    assert not torch.allclose(forward.memory, reverse.memory, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(forward.tracking, reverse.tracking, atol=1e-5, rtol=1e-5)


def test_overflow_path_is_fixed_size_finite_and_trainable():
    torch.manual_seed(14)
    model = tiny_merge(allow_untrained_overflow=True)
    memory = torch.randn(2, 8, 32)
    chunk = torch.randn(2, 8, 32)
    memory_mask = torch.tensor([
        [True, True, True, True, True, True, False, False],
        [True, True, True, True, True, True, False, False],
    ])
    chunk_mask = torch.tensor([
        [True, True, True, True, True, False, False, False],
        [True, True, True, True, True, False, False, False],
    ])

    result = model(memory, chunk, memory_mask, chunk_mask)
    assert result.memory.shape == (2, 8, 32)
    assert result.valid_mask.all()
    assert torch.isfinite(result.memory).all()
    assert torch.isfinite(result.tracking).all()

    result.memory.square().mean().backward()
    for parameter in (
        model.query_input.weight,
        model.retention.weight,
        model.tracking_strength.weight,
        model.readout.weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_mixed_batch_routes_rows_independently():
    torch.manual_seed(15)
    model = tiny_merge(allow_untrained_overflow=True).eval()
    memory = torch.randn(2, 8, 32)
    chunk = torch.randn(2, 8, 32)
    memory_mask = torch.tensor([
        [True, True, True, False, False, False, False, False],
        [True, True, True, True, True, True, False, False],
    ])
    chunk_mask = torch.tensor([
        [True, True, False, False, False, False, False, False],
        [True, True, True, True, True, False, False, False],
    ])

    result = model(memory, chunk, memory_mask, chunk_mask)

    expected_first = torch.cat((memory[0, :3], chunk[0, :2]))
    assert torch.equal(result.memory[0, :5], expected_first)
    assert not result.valid_mask[0, 5:].any()
    assert result.valid_mask[1].all()


def test_untrained_overflow_is_rejected_by_default():
    model = tiny_merge().eval()
    memory = torch.randn(1, 8, 32)
    chunk = torch.randn(1, 8, 32)
    memory_mask = torch.tensor([[True, True, True, True, True, True, False, False]])
    chunk_mask = torch.tensor([[True, True, True, True, True, False, False, False]])

    with pytest.raises(RuntimeError, match="overflow compression is an untrained"):
        model(memory, chunk, memory_mask, chunk_mask)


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
