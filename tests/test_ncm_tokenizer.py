import pytest
import torch
from torch.nn import functional as F

from cdlm.ncm_tokenizer import (
    MultiscaleResidualVectorQuantizer,
    NCMTokenizer,
    NCMTokenizerConfig,
)
from cdlm.ncm_tokenizer.quantizer import EMAVectorQuantizer


def tiny_config(**overrides) -> NCMTokenizerConfig:
    values = {
        "vocab_size": 97,
        "context_length": 8,
        "embed_dim": 32,
        "n_heads": 4,
        "encoder_layers": 1,
        "decoder_layers": 1,
        "mlp_ratio": 2.0,
        "dropout": 0.0,
        "levels": (1, 2, 4, 8),
        "codebook_sizes": (16, 16, 16, 16),
        "commitment_cost": 0.25,
        "ema_decay": 0.9,
        "restart_threshold": 0.0,
        "fine_drop_prob": 0.0,
        "fine_drop_min_keep": 1,
        "pad_token_id": 0,
    }
    values.update(overrides)
    return NCMTokenizerConfig(**values)


def test_default_config_is_coarse_to_fine_and_matches_context() -> None:
    config = NCMTokenizerConfig()
    assert config.levels[0] == 1
    assert config.levels[-1] == config.context_length
    assert all(a < b for a, b in zip(config.levels, config.levels[1:]))
    assert len(config.levels) == len(config.codebook_sizes)


def test_config_rejects_bad_level_schedule() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        tiny_config(levels=(1, 4, 4, 8))
    with pytest.raises(ValueError, match="final level"):
        tiny_config(levels=(1, 2, 4, 7))


def test_forward_emits_packed_codes_and_logits() -> None:
    model = NCMTokenizer(tiny_config()).eval()
    ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9], [4, 5, 6, 7, 8, 9, 0, 0]])
    mask = ids.ne(0)

    with torch.no_grad():
        output = model(ids, mask)

    assert output.logits.shape == (2, 8, 97)
    assert output.indices.shape == (2, sum((1, 2, 4, 8)))
    assert len(output.level_indices) == 4
    assert [item.shape[1] for item in output.level_indices] == [1, 2, 4, 8]
    assert output.selected_levels == 4
    assert torch.isfinite(output.logits).all()
    assert torch.isfinite(output.commitment_loss)


def test_codes_decode_to_the_same_cumulative_latent() -> None:
    model = NCMTokenizer(tiny_config()).eval()
    ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]])
    with torch.no_grad():
        output = model(ids)
        decoded_latents = model.quantizer.decode(output.indices)
        decoded_logits = model.decode(output.indices)
        prefix_logits = model.decode_multiscales(output.indices)

    torch.testing.assert_close(decoded_latents, output.z_hat, atol=1e-6, rtol=1e-6)
    assert decoded_logits.shape == (1, 8, 97)
    assert len(prefix_logits) == 4
    assert all(item.shape == (1, 8, 97) for item in prefix_logits)


def test_prefix_reconstructions_are_independent_snapshots() -> None:
    quantizer = MultiscaleResidualVectorQuantizer(
        levels=(1, 2, 4, 8),
        codebook_sizes=(16, 16, 16, 16),
        embed_dim=32,
        restart_threshold=0.0,
        fine_drop_prob=0.0,
    ).eval()
    ids = torch.randint(0, 16, (2, 15))
    prefixes = quantizer.decode_prefixes(ids)
    assert len(prefixes) == 4
    assert len({prefix.data_ptr() for prefix in prefixes}) == 4
    assert not torch.equal(prefixes[0], prefixes[-1])


def test_backward_reaches_encoder_decoder_and_residual_phi() -> None:
    model = NCMTokenizer(tiny_config())
    ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9], [4, 5, 6, 7, 8, 9, 0, 0]])
    mask = ids.ne(0)

    output = model(ids, mask)
    ce = F.cross_entropy(
        output.logits.reshape(-1, output.logits.shape[-1]),
        ids.reshape(-1),
        ignore_index=0,
    )
    loss = ce + output.commitment_loss
    loss.backward()

    assert model.encoder.token_embedding.weight.grad is not None
    assert model.decoder.output_projection.weight.grad is not None
    assert model.quantizer.quant_resi[0].conv.weight.grad is not None
    assert model.quantizer.codebooks[0].embedding.grad is None
    assert torch.isfinite(loss)


def test_fine_drop_samples_a_nonempty_prefix() -> None:
    model = NCMTokenizer(
        tiny_config(fine_drop_prob=1.0, fine_drop_min_keep=1)
    ).train()
    ids = torch.randint(1, 96, (4, 8))
    output = model(ids)
    assert 1 <= output.selected_levels < model.config.num_levels


def test_explicit_prefix_selection_overrides_legacy_fine_dropout() -> None:
    model = NCMTokenizer(
        tiny_config(fine_drop_prob=1.0, fine_drop_min_keep=1)
    ).train()
    ids = torch.randint(1, 96, (2, 8))

    output = model(ids, selected_levels=2)

    assert output.selected_levels == 2
    assert output.logits.shape == (2, 8, 97)
    assert torch.isfinite(output.logits).all()


@pytest.mark.parametrize("selected_levels", [0, 5])
def test_explicit_prefix_selection_rejects_out_of_range_values(
    selected_levels: int,
) -> None:
    quantizer = MultiscaleResidualVectorQuantizer(
        levels=(1, 2, 4, 8),
        codebook_sizes=(16, 16, 16, 16),
        embed_dim=32,
        fine_drop_prob=0.0,
    ).train()
    with pytest.raises(ValueError, match="selected_levels must be in"):
        quantizer(torch.randn(1, 8, 32), selected_levels=selected_levels)


def test_uniform_prefix_sampler_is_balanced_and_legacy_returns_none() -> None:
    from scripts.train_ncm_tokenizer import choose_training_prefix

    generator = torch.Generator().manual_seed(1234)
    counts = [0] * 12
    for _ in range(12_000):
        selected = choose_training_prefix(
            12, "uniform", torch.device("cpu"), generator=generator
        )
        assert selected is not None
        counts[selected - 1] += 1

    assert min(counts) > 850
    assert max(counts) < 1_150
    assert choose_training_prefix(
        12, "legacy_nested_dropout", torch.device("cpu")
    ) is None


def test_legacy_uniform_mixture_uses_uniform_prefixes_at_requested_rate() -> None:
    from scripts.train_ncm_tokenizer import choose_training_prefix

    generator = torch.Generator().manual_seed(9876)
    legacy_count = 0
    uniform_counts = [0] * 12
    for _ in range(12_000):
        selected = choose_training_prefix(
            12,
            "legacy_uniform_mix",
            torch.device("cpu"),
            generator=generator,
            uniform_mixture_probability=0.2,
        )
        if selected is None:
            legacy_count += 1
        else:
            uniform_counts[selected - 1] += 1

    # About 80% of microbatches keep legacy dropout; 20% draw a uniform prefix.
    assert 9_300 < legacy_count < 9_900
    assert min(uniform_counts) > 130
    assert max(uniform_counts) < 270


def test_legacy_uniform_mixture_probability_boundaries_and_validation() -> None:
    from scripts.train_ncm_tokenizer import choose_training_prefix

    generator = torch.Generator().manual_seed(4321)
    for _ in range(100):
        assert choose_training_prefix(
            12,
            "legacy_uniform_mix",
            torch.device("cpu"),
            generator=generator,
            uniform_mixture_probability=0.0,
        ) is None

    for _ in range(100):
        selected = choose_training_prefix(
            12,
            "legacy_uniform_mix",
            torch.device("cpu"),
            generator=generator,
            uniform_mixture_probability=1.0,
        )
        assert selected is not None
        assert 1 <= selected <= 12

    with pytest.raises(ValueError, match="must be in"):
        choose_training_prefix(
            12,
            "legacy_uniform_mix",
            torch.device("cpu"),
            uniform_mixture_probability=1.1,
        )


def test_resume_restores_lr_for_extended_schedule() -> None:
    from scripts.train_ncm_tokenizer import restore_scheduler_lr_for_step

    parameter_old = torch.nn.Parameter(torch.tensor(1.0))
    optimizer_old = torch.optim.AdamW([parameter_old], lr=1.0)
    scheduler_old = torch.optim.lr_scheduler.LambdaLR(
        optimizer_old, lambda step: max(0.0, 1.0 - step / 10.0)
    )
    for _ in range(10):
        optimizer_old.step()
        scheduler_old.step()

    parameter_new = torch.nn.Parameter(torch.tensor(1.0))
    optimizer_new = torch.optim.AdamW([parameter_new], lr=1.0)
    scheduler_new = torch.optim.lr_scheduler.LambdaLR(
        optimizer_new, lambda step: max(0.0, 1.0 - step / 100.0)
    )
    optimizer_new.load_state_dict(optimizer_old.state_dict())
    scheduler_new.load_state_dict(scheduler_old.state_dict())

    assert optimizer_new.param_groups[0]["lr"] == 0.0
    restore_scheduler_lr_for_step(optimizer_new, scheduler_new, global_step=10)
    assert optimizer_new.param_groups[0]["lr"] == pytest.approx(0.9)


def test_kmeans_initialization_updates_embedding_and_ema_together() -> None:
    codebook = EMAVectorQuantizer(
        codebook_size=4,
        embed_dim=2,
        decay=0.9,
        epsilon=1e-5,
        restart_threshold=0.0,
    )
    centers = torch.tensor(
        [[-5.0, -5.0], [-5.0, 5.0], [5.0, -5.0], [5.0, 5.0]]
    )
    samples = torch.cat(
        [center + 0.05 * torch.randn(32, 2) for center in centers], dim=0
    )
    codebook.initialize_from_kmeans(samples, iterations=8)

    torch.testing.assert_close(codebook.ema_count, torch.ones(4))
    torch.testing.assert_close(codebook.ema_sum, codebook.embedding)
    assert torch.all(codebook.embedding.norm(dim=-1) > 5.0)
    assignments = codebook._distances(samples).argmin(dim=-1)
    assert int(torch.unique(assignments).numel()) == 4


def test_training_data_kmeans_initializer_fits_all_residual_levels() -> None:
    from torch.utils.data import DataLoader

    from scripts.train_ncm_tokenizer import (
        initialize_codebooks_from_data,
        restore_scheduler_lr_for_step,
    )

    config = tiny_config()
    model = NCMTokenizer(config)
    token_batches = torch.randint(1, config.vocab_size, (16, config.context_length))
    loader = DataLoader(token_batches, batch_size=2, shuffle=False)

    initialize_codebooks_from_data(
        model,
        loader,
        torch.device("cpu"),
        amp_enabled=False,
        max_batches=8,
        max_vectors=64,
        kmeans_iters=3,
    )

    assert model.training
    for book in model.quantizer.codebooks:
        torch.testing.assert_close(book.ema_count, torch.ones_like(book.ema_count))
        torch.testing.assert_close(book.ema_sum, book.embedding)
        assert torch.isfinite(book.embedding).all()


def test_kmeans_initialization_requires_enough_samples() -> None:
    codebook = EMAVectorQuantizer(
        codebook_size=4,
        embed_dim=2,
        decay=0.9,
        epsilon=1e-5,
        restart_threshold=0.0,
    )
    with pytest.raises(ValueError, match="at least 4 vectors"):
        codebook.initialize_from_kmeans(torch.randn(3, 2))


def test_ema_updates_codebook_only_in_training_mode() -> None:
    quantizer = MultiscaleResidualVectorQuantizer(
        levels=(1, 2, 4, 8),
        codebook_sizes=(16, 16, 16, 16),
        embed_dim=32,
        ema_decay=0.9,
        restart_threshold=0.0,
    )
    z = torch.randn(4, 8, 32)
    before = quantizer.codebooks[0].embedding.clone()
    quantizer.eval()
    quantizer(z)
    torch.testing.assert_close(before, quantizer.codebooks[0].embedding)
    quantizer.train()
    quantizer(z)
    assert not torch.equal(before, quantizer.codebooks[0].embedding)


def test_dead_code_restart_keeps_ema_statistics_consistent() -> None:
    codebook = EMAVectorQuantizer(
        codebook_size=4,
        embed_dim=3,
        decay=0.9,
        epsilon=1e-5,
        restart_threshold=0.1,
    )
    codebook.ema_count.zero_()
    codebook.ema_sum.zero_()
    vectors = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    _, indices, _ = codebook(vectors)
    assert indices.shape == (1, 2)
    restarted = codebook.ema_count.eq(1.0)
    assert restarted.any()
    torch.testing.assert_close(
        codebook.embedding[restarted],
        codebook.ema_sum[restarted] / codebook.ema_count[restarted].unsqueeze(1),
    )


def test_all_padding_rows_remain_finite() -> None:
    model = NCMTokenizer(tiny_config()).eval()
    ids = torch.zeros((1, 8), dtype=torch.long)
    with torch.no_grad():
        output = model(ids)
    assert torch.isfinite(output.logits).all()



def test_russian_byte_level_bpe_roundtrip() -> None:
    from cdlm.encoder.data import train_bpe_tokenizer

    examples = [
        "Съешь ещё этих мягких французских булок, да выпей чаю.",
        "Нейросеть постепенно уточняет смысл текста: сначала общий контекст, затем детали.",
        "Ёжик шёл по лесу — вдруг пошёл дождь! 🌧️",
    ]
    tokenizer = train_bpe_tokenizer(
        examples,
        vocab_size=512,
        min_frequency=1,
    )
    for text in examples:
        encoded = tokenizer.encode(text).ids
        assert encoded
        assert tokenizer.decode(encoded) == text



def test_ema_ignores_invalid_padding_positions() -> None:
    codebook = EMAVectorQuantizer(
        codebook_size=8,
        embed_dim=4,
        decay=0.9,
        epsilon=1e-5,
        restart_threshold=0.0,
    ).train()
    vectors = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1000.0, 1000.0, 1000.0, 1000.0]]])
    valid_mask = torch.tensor([[True, False]])
    before = codebook.ema_count.clone()
    _, _, _ = codebook(vectors, valid_mask=valid_mask)
    changed = codebook.ema_count - before * codebook.decay
    assert int((changed > 0).sum().item()) == 1



def test_decode_accepts_attention_mask_and_returns_finite_logits() -> None:
    model = NCMTokenizer(tiny_config()).eval()
    ids = torch.tensor([[2, 3, 4, 5, 0, 0, 0, 0]])
    mask = ids.ne(0)
    with torch.inference_mode():
        indices = model.encode(ids, mask)
        logits = model.decode(indices, attention_mask=mask)
        prefixes = model.decode_multiscales(indices, attention_mask=mask)
    assert logits.shape == (1, 8, 97)
    assert len(prefixes) == 4
    assert torch.isfinite(logits).all()
    assert all(torch.isfinite(prefix).all() for prefix in prefixes)


def test_coarse_contributions_do_not_leak_into_padded_positions() -> None:
    quantizer = MultiscaleResidualVectorQuantizer(
        levels=(1, 2, 4, 8),
        codebook_sizes=(16, 16, 16, 16),
        embed_dim=32,
        restart_threshold=0.0,
        fine_drop_prob=0.0,
    ).eval()
    z = torch.randn(1, 8, 32)
    mask = torch.tensor([[True, True, True, True, False, False, False, False]])
    output = quantizer(z, valid_mask=mask)
    for prefix in output.prefixes:
        assert torch.count_nonzero(prefix[:, 4:]) == 0



def test_evaluate_masks_padding_and_supports_full_split() -> None:
    from torch.utils.data import DataLoader

    from scripts.train_ncm_tokenizer import evaluate

    config = tiny_config()
    model = NCMTokenizer(config).eval()
    rows = torch.tensor(
        [
            [2, 3, 4, 0, 0, 0, 0, 0],
            [5, 6, 7, 8, 0, 0, 0, 0],
            [9, 10, 11, 12, 13, 14, 15, 16],
        ],
        dtype=torch.long,
    )
    loader = DataLoader(rows, batch_size=2, shuffle=False)

    with torch.inference_mode():
        expected = model(rows, rows.ne(config.pad_token_id))
    expected_assignments = []
    valid_mask = rows.ne(config.pad_token_id)
    for level_ids in expected.level_indices:
        level_valid = model.quantizer._resize_valid_mask(
            valid_mask, level_ids.shape[1]
        )
        expected_assignments.append(int(level_valid.sum().item()))

    full_metrics = evaluate(
        model, loader, torch.device("cpu"), config.pad_token_id,
        amp_enabled=False, max_batches=0,
    )
    assert full_metrics["evaluation_sequences"] == 3
    assert full_metrics["validation_tokens"] == int(valid_mask.sum().item())
    assert 0.0 <= full_metrics["val_final_sequence_accuracy"] <= 1.0
    for level_index, expected_count in enumerate(expected_assignments, 1):
        assert full_metrics[f"level_{level_index}_codebook_assignments"] == expected_count

    partial_metrics = evaluate(
        model, loader, torch.device("cpu"), config.pad_token_id,
        amp_enabled=False, max_batches=1,
    )
    assert partial_metrics["evaluation_sequences"] == 2
    assert partial_metrics["validation_tokens"] == int(valid_mask[:2].sum().item())


def test_learning_rate_scale_warms_up_and_decays_to_floor() -> None:
    from scripts.train_ncm_tokenizer import build_learning_rate_scale

    scale = build_learning_rate_scale(
        learning_rate=3e-4,
        min_learning_rate=3e-5,
        total_steps=100,
        warmup_steps=10,
    )
    floor = 0.1
    assert scale(0) == pytest.approx(floor + (1.0 - floor) / 10)
    assert scale(9) == pytest.approx(1.0)
    assert scale(10) == pytest.approx(1.0)
    assert floor < scale(50) < 1.0
    assert scale(100) == pytest.approx(floor)
    assert scale(10) >= scale(50) >= scale(100)


def test_train_cli_accepts_absolute_scheduler_and_full_eval_args(monkeypatch) -> None:
    import sys

    from scripts.train_ncm_tokenizer import parse_args

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_ncm_tokenizer.py",
            "--warmup-steps", "1000",
            "--min-learning-rate", "3e-5",
            "--eval-batches", "0",
            "--prefix-sampling-strategy", "uniform",
        ],
    )
    args = parse_args()
    assert args.warmup_steps == 1000
    assert args.min_learning_rate == pytest.approx(3e-5)
    assert args.eval_batches == 0
    assert args.prefix_sampling_strategy == "uniform"

def test_train_cli_accepts_legacy_uniform_mix_args(monkeypatch) -> None:
    import sys

    from scripts.train_ncm_tokenizer import parse_args

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_ncm_tokenizer.py",
            "--prefix-sampling-strategy", "legacy_uniform_mix",
            "--uniform-mixture-probability", "0.2",
        ],
    )
    args = parse_args()
    assert args.prefix_sampling_strategy == "legacy_uniform_mix"
    assert args.uniform_mixture_probability == pytest.approx(0.2)
