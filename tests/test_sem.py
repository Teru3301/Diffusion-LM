import torch

from cdlm.merge.sem import SemanticEmbeddingMerger, semantic_distillation_loss
from cdlm.merge.teacher import ContextualTeacher, ContextualTeacherConfig
from cdlm.ncm_tokenizer.config import NCMTokenizerConfig
from cdlm.ncm_tokenizer.model import Encoder


def tiny_sem():
    return SemanticEmbeddingMerger(
        embed_dim=32, slots=8, input_layers=1,
        perceiver_layers=1, num_heads=4,
        ffn_multiplier=2, dropout=0.0,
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


def test_semantic_distillation_loss_supports_negative_bank_and_gradients():
    torch.manual_seed(403)
    model = tiny_sem()
    memory = torch.randn(2, 8, 32, requires_grad=True)
    chunk = torch.randn(2, 8, 32, requires_grad=True)
    full = torch.ones(2, 8, dtype=torch.bool)
    output = model(memory, chunk, full, full)
    teacher = torch.randn(2, 16, 32)
    teacher_mask = torch.ones(2, 16, dtype=torch.bool)
    bank = torch.randn(12, 32)
    losses = semantic_distillation_loss(output, teacher, teacher_mask, negative_bank=bank)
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


def test_contextual_teacher_masks_tokens_and_returns_mlm_logits():
    torch.manual_seed(404)
    config = ContextualTeacherConfig(
        vocab_size=64, context_length=16, embed_dim=32,
        num_layers=2, num_heads=4, ffn_multiplier=2, dropout=0.0,
    )
    teacher = ContextualTeacher(config)
    ids = torch.randint(4, 64, (2, 16))
    mask = torch.ones_like(ids, dtype=torch.bool)
    selected = torch.zeros_like(mask)
    selected[:, 3:6] = True
    hidden = teacher.encode(ids, mask, selected)
    logits = teacher.mlm_logits(hidden, selected)
    assert hidden.shape == (2, 16, 32)
    assert logits.shape == (6, 64)
    assert torch.isfinite(hidden).all()
    assert torch.isfinite(logits).all()


def test_contextual_teacher_can_initialize_from_fourier_encoder():
    config = NCMTokenizerConfig(
        vocab_size=64, context_length=8, embed_dim=16,
        n_heads=4, encoder_layers=0, decoder_layers=1,
        pre_quant_groupnorm=4, levels=(1, 4, 8),
        codebook_sizes=(8, 8, 8), dropout=0.0,
    )
    encoder = Encoder(config)

    class TokenizerStub:
        pass

    tokenizer = TokenizerStub()
    tokenizer.config = config
    tokenizer.encoder = encoder
    teacher = ContextualTeacher.from_tokenizer(
        tokenizer, num_layers=2, num_heads=4,
        ffn_multiplier=2, dropout=0.0, target_length=16,
    )
    assert teacher.config.context_length == 16
    assert torch.equal(teacher.token_embedding.weight, encoder.token_embedding.weight)
    assert teacher.position_embedding.weight.shape == (16, 16)
    assert len(teacher.layers) == 2


def test_teacher_checkpoint_roundtrip():
    config = ContextualTeacherConfig(
        vocab_size=32, context_length=16, embed_dim=16,
        num_layers=1, num_heads=4, ffn_multiplier=2, dropout=0.0,
    )
    model = ContextualTeacher(config)
    checkpoint = {
        "stage": "sem_contextual_teacher_v1",
        "model_config": config.to_dict(),
        "model": model.state_dict(),
    }
    restored = ContextualTeacher.from_checkpoint(checkpoint)
    assert restored.config == config
    for key, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key])

def test_article_aware_contrastive_masks_same_article_queue_negatives():
    torch.manual_seed(408)
    model = tiny_sem()
    full = torch.ones(2, 8, dtype=torch.bool)
    output = model(torch.randn(2, 8, 32), torch.randn(2, 8, 32), full, full)
    teacher = torch.randn(2, 16, 32)
    teacher_mask = torch.ones(2, 16, dtype=torch.bool)
    groups = torch.tensor([17, 17])
    base = semantic_distillation_loss(
        output, teacher, teacher_mask, group_ids=groups
    )
    same_article_queue = semantic_distillation_loss(
        output, teacher, teacher_mask,
        group_ids=groups,
        negative_bank=torch.randn(5, 32),
        negative_bank_groups=torch.tensor([17, 17, 17, 17, 17]),
    )
    other_article_queue = semantic_distillation_loss(
        output, teacher, teacher_mask,
        group_ids=groups,
        negative_bank=torch.randn(5, 32),
        negative_bank_groups=torch.tensor([21, 22, 23, 24, 25]),
    )
    assert torch.allclose(
        base["contrastive_loss"], same_article_queue["contrastive_loss"], atol=1e-6
    )
    assert other_article_queue["contrastive_loss"] > base["contrastive_loss"]


def test_semantic_distillation_uses_same_article_as_multiple_positives():
    torch.manual_seed(409)
    model = tiny_sem()
    full = torch.ones(2, 8, dtype=torch.bool)
    output = model(torch.randn(2, 8, 32), torch.randn(2, 8, 32), full, full)
    teacher = torch.randn(2, 16, 32)
    teacher_mask = torch.ones(2, 16, dtype=torch.bool)
    losses = semantic_distillation_loss(
        output, teacher, teacher_mask, group_ids=torch.tensor([4, 4])
    )
    assert torch.isfinite(losses["contrastive_loss"])
    assert losses["contrastive_loss"].item() == 0.0


def test_retrieval_metrics_separate_pair_from_article_matches():
    from scripts.train_sem import compute_retrieval_metrics

    student = torch.eye(4)
    teacher = torch.tensor([
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0],
    ])
    groups = torch.tensor([10, 10, 20, 20])
    metrics = compute_retrieval_metrics(
        student, teacher, student, groups, temperature=0.1
    )
    assert metrics["val_retrieval_recall@1"] == 0.0
    assert metrics["val_article_retrieval_recall@1"] == 1.0
    assert metrics["val_input_article_retrieval_recall@1"] == 1.0
    assert metrics["val_article_contrastive_loss"] < metrics["val_global_contrastive_loss"]


def _checkpoint_metrics(
    *, semantic, coverage, pair1, pair5, pair10, article1, article5,
    article10, global_loss, article_loss, commitment,
):
    return {
        "val_semantic_cosine": semantic,
        "val_coverage_similarity": coverage,
        "val_retrieval_recall@1": pair1,
        "val_retrieval_recall@5": pair5,
        "val_retrieval_recall@10": pair10,
        "val_article_retrieval_recall@1": article1,
        "val_article_retrieval_recall@5": article5,
        "val_article_retrieval_recall@10": article10,
        "val_global_contrastive_loss": global_loss,
        "val_article_contrastive_loss": article_loss,
        "val_commitment_loss": commitment,
    }


def test_full_validation_selection_prefers_semantic_retrieval_over_small_commitment():
    from scripts.train_sem import choose_full_validation_candidate

    early = {
        "checkpoint": "early.pt",
        "global_step": 200,
        "metrics": _checkpoint_metrics(
            semantic=0.381, coverage=0.295, pair1=0.0024, pair5=0.0098,
            pair10=0.0196, article1=0.0128, article5=0.0406,
            article10=0.0759, global_loss=8.034, article_loss=6.130,
            commitment=1.078,
        ),
    }
    late = {
        "checkpoint": "late.pt",
        "global_step": 2000,
        "metrics": _checkpoint_metrics(
            semantic=0.488, coverage=0.295, pair1=0.0050, pair5=0.0279,
            pair10=0.0460, article1=0.0199, article5=0.0827,
            article10=0.1296, global_loss=7.992, article_loss=6.100,
            commitment=1.907,
        ),
    }

    selected, scored = choose_full_validation_candidate([early, late])
    assert selected["checkpoint"] == "late.pt"
    assert selected["selection_score"] > 0.5
    assert scored[0]["selection_score"] < scored[1]["selection_score"]


def test_full_validation_selection_is_independent_of_candidate_order():
    from scripts.train_sem import choose_full_validation_candidate

    early = {
        "checkpoint": "early.pt",
        "global_step": 200,
        "metrics": _checkpoint_metrics(
            semantic=0.38, coverage=0.28, pair1=0.001, pair5=0.01,
            pair10=0.02, article1=0.01, article5=0.04, article10=0.07,
            global_loss=8.1, article_loss=6.2, commitment=1.0,
        ),
    }
    late = {
        "checkpoint": "late.pt",
        "global_step": 2000,
        "metrics": _checkpoint_metrics(
            semantic=0.49, coverage=0.30, pair1=0.005, pair5=0.03,
            pair10=0.05, article1=0.02, article5=0.08, article10=0.13,
            global_loss=8.0, article_loss=6.1, commitment=1.9,
        ),
    }
    selected_forward, _ = choose_full_validation_candidate([early, late])
    selected_reverse, _ = choose_full_validation_candidate([late, early])
    assert selected_forward["checkpoint"] == "late.pt"
    assert selected_reverse["checkpoint"] == "late.pt"


def test_preview_selection_score_tracks_semantic_and_retrieval_quality():
    from scripts.train_sem import preview_selection_score

    early = {
        "val_semantic_cosine": 0.38,
        "val_coverage_similarity": 0.29,
        "val_retrieval_recall@1": 0.06,
        "val_retrieval_recall@5": 0.34,
        "val_retrieval_recall@10": 0.50,
        "val_article_retrieval_recall@1": 0.26,
        "val_article_retrieval_recall@5": 0.78,
        "val_article_retrieval_recall@10": 0.86,
    }
    late = {
        "val_semantic_cosine": 0.49,
        "val_coverage_similarity": 0.30,
        "val_retrieval_recall@1": 0.22,
        "val_retrieval_recall@5": 0.55,
        "val_retrieval_recall@10": 0.78,
        "val_article_retrieval_recall@1": 0.47,
        "val_article_retrieval_recall@5": 0.91,
        "val_article_retrieval_recall@10": 0.97,
    }
    assert preview_selection_score(late) > preview_selection_score(early)


def test_slot_compression_metrics_measure_both_halves_and_slot_usage():
    from scripts.train_sem import (
        compute_slot_compression_batch_stats,
        finalize_slot_compression_metrics,
    )

    student = torch.eye(4).unsqueeze(0)
    teacher = torch.cat((student, student), dim=1)
    student_mask = torch.ones(1, 4, dtype=torch.bool)
    teacher_mask = torch.ones(1, 8, dtype=torch.bool)
    pq_indices = torch.tensor([[[0, 0], [1, 1], [0, 1], [1, 0]]])

    source_pq_indices = pq_indices.repeat(1, 2, 1)
    stats = compute_slot_compression_batch_stats(
        student, student_mask, teacher, teacher_mask, pq_indices,
        codebook_size=4,
        source_slots=teacher,
        source_mask=torch.ones(1, 8, dtype=torch.bool),
        source_pq_indices=source_pq_indices,
    )
    metrics = finalize_slot_compression_metrics(stats)

    assert metrics["val_slot_teacher_to_memory_cosine"] == 1.0
    assert metrics["val_slot_first_half_coverage_cosine"] == 1.0
    assert metrics["val_slot_second_half_coverage_cosine"] == 1.0
    assert metrics["val_slot_memory_to_teacher_cosine"] == 1.0
    assert metrics["val_slot_mean_pairwise_cosine"] == 0.0
    assert abs(metrics["val_slot_effective_count_per_example"] - 4.0) < 1e-5
    assert metrics["val_slot_dead_fraction_per_example"] == 0.0
    assert metrics["val_pq_codebook_utilization_mean"] == 0.5
    assert metrics["val_source_pq_codebook_utilization_mean"] == 0.5
    assert metrics["val_slot_source_teacher_to_memory_cosine"] == 1.0


def test_slot_usage_is_measured_per_example_not_hidden_by_dataset_aggregation():
    from scripts.train_sem import (
        compute_slot_compression_batch_stats,
        finalize_slot_compression_metrics,
    )

    student = torch.eye(4).unsqueeze(0).repeat(2, 1, 1)
    teacher = torch.zeros(2, 8, 4)
    teacher[0, :, 0] = 1.0
    teacher[1, :, 1] = 1.0
    source = torch.eye(4).repeat(2, 2, 1)
    student_mask = torch.ones(2, 4, dtype=torch.bool)
    teacher_mask = torch.ones(2, 8, dtype=torch.bool)
    source_mask = torch.ones(2, 8, dtype=torch.bool)
    output_codes = torch.zeros(2, 4, 2, dtype=torch.long)
    source_codes = torch.zeros(2, 8, 2, dtype=torch.long)

    stats = compute_slot_compression_batch_stats(
        student, student_mask, teacher, teacher_mask, output_codes,
        codebook_size=4,
        source_slots=source,
        source_mask=source_mask,
        source_pq_indices=source_codes,
    )
    metrics = finalize_slot_compression_metrics(stats)

    # Every sample uses only one of four output slots, even though the
    # aggregate over two examples would make two slots appear active.
    assert abs(metrics["val_slot_effective_count_per_example"] - 1.0) < 1e-5
    assert abs(metrics["val_slot_dead_fraction_per_example"] - 0.75) < 1e-5
    assert metrics["val_slot_global_effective_count"] > 1.0
    assert metrics["val_slot_global_dead_fraction"] == 0.5

# Keep the latest slot-usage diagnostics covered by CPU-only CI.
