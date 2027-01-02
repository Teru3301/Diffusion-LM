import torch

from cdlm.merge.readout import MergeTextReadout


def test_readout_reconstructs_full_two_chunk_target_shape_and_has_gradients():
    torch.manual_seed(201)
    batch, slots, embed_dim, vocab_size = 2, 8, 32, 127
    model = MergeTextReadout(
        embed_dim=embed_dim,
        vocab_size=vocab_size,
        max_output_length=2 * slots,
        num_layers=2,
        num_heads=4,
        ffn_multiplier=2,
        dropout=0.0,
    )
    memory = torch.randn(batch, slots, embed_dim, requires_grad=True)
    memory_mask = torch.ones(batch, slots, dtype=torch.bool)
    target_mask = torch.ones(batch, 2 * slots, dtype=torch.bool)

    logits = model(memory, memory_mask, target_mask)

    assert logits.shape == (batch, 2 * slots, vocab_size)
    assert torch.isfinite(logits).all()
    logits.square().mean().backward()
    assert memory.grad is not None
    assert memory.grad.abs().sum() > 0
    assert model.target_queries.grad is not None


def test_readout_supports_full_256_position_target_and_padding():
    torch.manual_seed(202)
    model = MergeTextReadout(
        embed_dim=32,
        vocab_size=53,
        max_output_length=256,
        num_layers=1,
        num_heads=4,
        ffn_multiplier=2,
        dropout=0.0,
    )
    memory = torch.randn(1, 128, 32)
    memory_mask = torch.ones(1, 128, dtype=torch.bool)
    target_mask = torch.arange(256).unsqueeze(0) < 211

    logits = model(memory, memory_mask, target_mask)

    assert logits.shape == (1, 256, 53)
    assert torch.isfinite(logits).all()
