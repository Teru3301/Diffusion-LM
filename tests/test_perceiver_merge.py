import pytest
import torch

from cdlm.merge.perceiver import PerceiverMemoryMerge


def tiny_merge():
    return PerceiverMemoryMerge(
        embed_dim=32,
        slots=8,
        input_layers=1,
        perceiver_layers=2,
        num_heads=4,
        ffn_multiplier=2,
        dropout=0.0,
    )


def test_two_full_length_inputs_are_compressed_to_fixed_budget():
    torch.manual_seed(101)
    model = tiny_merge().eval()
    memory = torch.randn(2, 8, 32)
    chunk = torch.randn(2, 8, 32)
    full_mask = torch.ones(2, 8, dtype=torch.bool)

    result = model(memory, chunk, full_mask, full_mask)

    assert result.memory.shape == (2, 8, 32)
    assert result.valid_mask.shape == (2, 8)
    assert result.valid_mask.all()
    assert torch.isfinite(result.memory).all()


def test_output_mask_tracks_total_valid_length_and_caps_at_slots():
    torch.manual_seed(102)
    model = tiny_merge().eval()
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

    expected = torch.tensor([
        [True, True, True, True, True, False, False, False],
        [True, True, True, True, True, True, True, True],
    ])
    assert torch.equal(result.valid_mask, expected)
    assert torch.equal(result.memory[0, 5:], torch.zeros_like(result.memory[0, 5:]))


def test_both_inputs_have_a_differentiable_effect_on_the_output():
    torch.manual_seed(103)
    model = tiny_merge().eval()
    memory = torch.randn(1, 8, 32, requires_grad=True)
    chunk = torch.randn(1, 8, 32, requires_grad=True)
    full_mask = torch.ones(1, 8, dtype=torch.bool)

    result = model(memory, chunk, full_mask, full_mask)
    result.memory.square().mean().backward()

    assert memory.grad is not None
    assert chunk.grad is not None
    assert torch.isfinite(memory.grad).all()
    assert torch.isfinite(chunk.grad).all()
    assert memory.grad.abs().sum() > 0
    assert chunk.grad.abs().sum() > 0
    assert model.latent_queries.grad is not None
    assert model.latent_queries.grad.abs().sum() > 0


def test_merge_is_directional_and_distinguishes_the_two_roles():
    torch.manual_seed(104)
    model = tiny_merge().eval()
    memory = torch.randn(1, 8, 32)
    chunk = torch.randn(1, 8, 32)
    memory_mask = torch.ones(1, 8, dtype=torch.bool)
    chunk_mask = torch.ones(1, 8, dtype=torch.bool)

    forward = model(memory, chunk, memory_mask, chunk_mask).memory
    reverse = model(chunk, memory, chunk_mask, memory_mask).memory

    assert not torch.allclose(forward, reverse, atol=1e-6, rtol=1e-6)


def test_one_empty_side_is_supported_but_both_empty_are_rejected():
    torch.manual_seed(105)
    model = tiny_merge().eval()
    memory = torch.randn(2, 8, 32)
    chunk = torch.randn(2, 8, 32)
    empty = torch.zeros(2, 8, dtype=torch.bool)
    full = torch.ones(2, 8, dtype=torch.bool)

    result = model(memory, chunk, empty, full)
    assert result.valid_mask.all()
    assert torch.isfinite(result.memory).all()

    with pytest.raises(ValueError, match="at least one valid"):
        model(memory, chunk, empty, empty)


def test_non_prefix_masks_are_rejected():
    model = tiny_merge()
    memory = torch.randn(1, 8, 32)
    chunk = torch.randn(1, 8, 32)
    bad_mask = torch.tensor([[True, False, True, False, False, False, False, False]])
    full_mask = torch.ones(1, 8, dtype=torch.bool)

    with pytest.raises(ValueError, match="right-padded prefix"):
        model(memory, chunk, bad_mask, full_mask)
