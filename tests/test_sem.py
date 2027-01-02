import torch

from cdlm.merge.sem import (
    SEMOutput,
    SemanticEmbeddingMerger,
    build_long_context_teacher,
    semantic_distillation_loss,
)
from cdlm.ncm_tokenizer.config import NCMTokenizerConfig
from cdlm.ncm_tokenizer.model import Encoder


def tiny_sem():
    return SemanticEmbeddingMerger(
        embed_dim=32,
        slots=8,
        input_layers=1,
        perceiver_layers=1,
        num_heads=4,
        ffn_multiplier=2,
        dropout=0.0,
    )


def test_sem_compresses_two_full_inputs_to_fixed_memory_and_pool():
    torch.manual_seed(401)
    model = tiny_sem().eval()
    memory = torch.randn(2, 8, 32)
    chunk = torch.randn(2, 8, 32)
    full = torch.ones(2, 8, dtype=torch.bool)

    result = model(memory, chunk, full, full)

    assert result.memory.shape == (2, 8, 32)
    assert result.valid_mask.shape == (2, 8)
    assert result.pooled.shape == (2, 32)
    assert result.valid_mask.all()
    assert torch.isfinite(result.memory).all()
    assert torch.isfinite(result.pooled).all()


def test_sem_receives_gradients_from_both_inputs_and_pool():
    torch.manual_seed(402)
    model = tiny_sem().eval()
    memory = torch.randn(1, 8, 32, requires_grad=True)
    chunk = torch.randn(1, 8, 32, requires_grad=True)
    full = torch.ones(1, 8, dtype=torch.bool)

    result = model(memory, chunk, full, full)
    result.pooled.square().mean().backward()

    assert memory.grad is not None and memory.grad.abs().sum() > 0
    assert chunk.grad is not None and chunk.grad.abs().sum() > 0
    assert model.compressor.latent_queries.grad is not None
    assert model.pool_score.weight.grad is not None


def test_semantic_distillation_loss_is_finite_and_differentiable():
    torch.manual_seed(403)
    model = tiny_sem()
    memory = torch.randn(2, 8, 32, requires_grad=True)
    chunk = torch.randn(2, 8, 32, requires_grad=True)
    full = torch.ones(2, 8, dtype=torch.bool)
    output = model(memory, chunk, full, full)
    teacher = torch.randn(2, 16, 32)
    teacher_mask = torch.ones(2, 16, dtype=torch.bool)

    losses = semantic_distillation_loss(output, teacher, teacher_mask)
    losses["loss"].backward()

    assert torch.isfinite(losses["loss"])
    assert torch.isfinite(losses["cosine_loss"])
    assert torch.isfinite(losses["contrastive_loss"])
    assert torch.isfinite(losses["coverage_loss"])
    assert memory.grad is not None and memory.grad.abs().sum() > 0
    assert chunk.grad is not None and chunk.grad.abs().sum() > 0


def test_semantic_distillation_supports_single_item_batch():
    model = tiny_sem().eval()
    full = torch.ones(1, 8, dtype=torch.bool)
    output = model(torch.randn(1, 8, 32), torch.randn(1, 8, 32), full, full)
    teacher = torch.randn(1, 16, 32)
    teacher_mask = torch.ones(1, 16, dtype=torch.bool)

    losses = semantic_distillation_loss(output, teacher, teacher_mask)

    assert torch.isfinite(losses["loss"])
    assert losses["contrastive_loss"].item() == 0.0
    assert losses["retrieval_accuracy"].item() == 1.0


def test_long_context_teacher_interpolates_position_embeddings_and_freezes():
    config = NCMTokenizerConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        n_heads=4,
        encoder_layers=1,
        decoder_layers=1,
        pre_quant_groupnorm=4,
        levels=(1, 4, 8),
        codebook_sizes=(8, 8, 8),
        dropout=0.0,
    )
    source_encoder = Encoder(config)
    model_state = {
        f"encoder.{key}": value.detach().clone()
        for key, value in source_encoder.state_dict().items()
    }

    teacher = build_long_context_teacher(config, model_state, target_length=16)
    tokens = torch.randint(1, config.vocab_size, (2, 16))
    padding_mask = torch.zeros_like(tokens, dtype=torch.bool)
    output = teacher(tokens, padding_mask)

    assert output.shape == (2, 16, config.embed_dim)
    assert teacher.position_embedding.weight.shape == (16, config.embed_dim)
    assert all(not parameter.requires_grad for parameter in teacher.parameters())
    assert not teacher.training
