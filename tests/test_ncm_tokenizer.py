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
    assert config.codebook_sizes == (4096,) * 12


def test_context_derived_ncm_ladders_match_128_and_256() -> None:
    from cdlm.ncm_tokenizer.config import default_levels

    expected_128 = (1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128)
    expected_256 = (1, 16, 32, 48, 64, 80, 104, 128, 152, 184, 216, 256)
    assert default_levels(128) == expected_128
    assert default_levels(256) == expected_256
    assert NCMTokenizerConfig(context_length=128).levels == expected_128
    assert NCMTokenizerConfig(context_length=256).levels == expected_256
    assert sum(expected_128) == 641
    assert sum(expected_256) == 1281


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



def test_learned_l1_cascade_starts_as_average_pool_and_repeat_expansion() -> None:
    quantizer = MultiscaleResidualVectorQuantizer(
        levels=(1, 2, 4, 8),
        codebook_sizes=(16, 16, 16, 16),
        embed_dim=4,
        quant_resi_ratio=0.0,
        learned_l1_sampling=True,
        learned_l1_cascade=True,
        learned_l1_cascade_base=2,
    ).eval()
    features = torch.randn(3, 8, 4)

    coarse = quantizer._downsample(features, target_length=1)
    expected_coarse = features.mean(dim=1, keepdim=True)
    torch.testing.assert_close(coarse, expected_coarse, atol=1e-6, rtol=1e-6)

    expanded = quantizer._level_contribution(coarse, level_index=0)
    expected_expanded = expected_coarse.expand(-1, 8, -1)
    torch.testing.assert_close(expanded, expected_expanded, atol=1e-6, rtol=1e-6)


def test_learned_l1_down_and_up_sampling_receive_vq_gradients() -> None:
    quantizer = MultiscaleResidualVectorQuantizer(
        levels=(1, 2, 4, 8),
        codebook_sizes=(16, 16, 16, 16),
        embed_dim=4,
        quant_resi_ratio=0.0,
        restart_threshold=0.0,
        learned_l1_sampling=True,
        learned_l1_cascade=True,
        learned_l1_cascade_base=2,
    ).train()
    features = torch.randn(2, 8, 4)
    output = quantizer(features, selected_levels=1)

    output.commitment_loss.backward()

    down_gradients = [
        layer.weight.grad
        for layer in quantizer.learned_down_l1
        if isinstance(layer, torch.nn.Conv1d)
    ]
    up_gradients = [
        layer.weight.grad
        for layer in quantizer.learned_up_l1
        if isinstance(layer, torch.nn.ConvTranspose1d)
    ]
    assert down_gradients and up_gradients
    assert all(gradient is not None for gradient in down_gradients + up_gradients)
    assert sum(float(gradient.abs().sum()) for gradient in down_gradients) > 0.0
    assert sum(float(gradient.abs().sum()) for gradient in up_gradients) > 0.0


def test_learned_l1_prefix_decoding_matches_forward_latents() -> None:
    config = tiny_config(
        learned_l1_sampling=True,
        learned_l1_cascade=True,
        learned_l1_cascade_base=2,
    )
    model = NCMTokenizer(config).eval()
    ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9], [4, 5, 6, 7, 8, 9, 0, 0]])
    mask = ids.ne(0)

    with torch.no_grad():
        output = model(ids, mask)
        decoded = model.quantizer.decode(
            output.indices, valid_mask=mask
        )

    torch.testing.assert_close(decoded, output.z_hat, atol=1e-6, rtol=1e-6)


def test_legacy_config_without_learned_l1_fields_remains_compatible() -> None:
    values = tiny_config().to_dict()
    values.pop("learned_l1_sampling")
    values.pop("learned_l1_cascade")
    values.pop("learned_l1_cascade_base")

    restored = NCMTokenizerConfig.from_dict(values)

    assert restored.learned_l1_sampling is False
    assert restored.learned_l1_cascade is False
    assert restored.learned_l1_cascade_base == 4
    assert restored.learned_l1_cascade_norm is False
    assert restored.learned_l1_cascade_norm_final is False


def test_learned_l1_cascade_groupnorm_matches_upstream_layout_and_state_dict() -> None:
    common = dict(
        levels=(1, 2, 4, 8),
        codebook_sizes=(16, 16, 16, 16),
        embed_dim=32,
        quant_resi_ratio=0.0,
        learned_l1_sampling=True,
        learned_l1_cascade=True,
        learned_l1_cascade_base=2,
    )
    plain = MultiscaleResidualVectorQuantizer(**common)
    normalized = MultiscaleResidualVectorQuantizer(
        **common,
        learned_l1_cascade_norm=True,
        learned_l1_cascade_norm_final=True,
    )

    down = list(normalized.learned_down_l1.children())
    up = list(normalized.learned_up_l1.children())

    assert [type(layer) for layer in down] == [
        torch.nn.Conv1d,
        torch.nn.GroupNorm,
        torch.nn.Conv1d,
        torch.nn.GroupNorm,
        torch.nn.Conv1d,
        torch.nn.GroupNorm,
    ]
    assert [type(layer) for layer in up] == [
        torch.nn.ConvTranspose1d,
        torch.nn.GroupNorm,
        torch.nn.ConvTranspose1d,
        torch.nn.GroupNorm,
        torch.nn.ConvTranspose1d,
    ]
    norms = [layer for layer in (*down, *up) if isinstance(layer, torch.nn.GroupNorm)]
    assert all(norm.num_groups == 8 for norm in norms)
    assert all(norm.num_channels == 32 for norm in norms)
    assert all(norm.affine is False for norm in norms)
    # affine=False GroupNorms add no parameters or buffers. Inserting them
    # into Sequential shifts numeric child names for later convolutions, so
    # compare serialized tensor counts/sizes rather than state-dict key strings.
    plain_state = plain.state_dict()
    normalized_state = normalized.state_dict()
    assert len(plain_state) == len(normalized_state)
    assert sum(value.numel() for value in plain_state.values()) == sum(
        value.numel() for value in normalized_state.values()
    )
    assert all(not norm.state_dict() for norm in norms)

    features = torch.randn(2, 8, 32)
    coarse = normalized._downsample(features, target_length=1)
    assert coarse.shape == (2, 1, 32)
    torch.testing.assert_close(
        coarse.float().square().mean().sqrt(),
        torch.tensor(1.0),
        atol=1e-5,
        rtol=1e-5,
    )
    expanded = normalized._level_contribution(coarse, level_index=0)
    assert expanded.shape == features.shape
    assert torch.isfinite(expanded).all()


def test_training_cli_derives_128_level_schedule_from_context(monkeypatch) -> None:
    import sys

    from scripts.train_ncm_tokenizer import make_config, parse_args

    monkeypatch.setattr(
        sys, "argv", ["train_ncm_tokenizer.py", "--context-length", "128"]
    )
    args = parse_args()
    config = make_config(args, vocab_size=97, pad_id=0)

    assert config.context_length == 128
    assert config.levels == (1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128)
    assert config.total_codes == 641


def test_training_cli_exposes_learned_l1_cascade(monkeypatch) -> None:
    import sys

    from scripts.train_ncm_tokenizer import make_config, parse_args

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_ncm_tokenizer.py",
            "--learned-l1-sampling",
            "--learned-l1-cascade",
            "--learned-l1-cascade-base",
            "4",
        ],
    )
    args = parse_args()
    config = make_config(args, vocab_size=97, pad_id=0)

    assert config.learned_l1_sampling is True
    assert config.learned_l1_cascade is True
    assert config.learned_l1_cascade_base == 4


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
            "--adam-beta1", "0.9",
            "--adam-beta2", "0.95",
            "--final-prefix-ce-weight", "1.0",
        ],
    )
    args = parse_args()
    assert args.warmup_steps == 1000
    assert args.min_learning_rate == pytest.approx(3e-5)
    assert args.eval_batches == 0
    assert args.prefix_sampling_strategy == "uniform"
    assert args.codebook_size == 4096

def test_kmeans_cli_rejects_insufficient_calibration_capacity(monkeypatch) -> None:
    import sys

    from scripts.train_ncm_tokenizer import parse_args

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_ncm_tokenizer.py",
            "--codebook-size", "4096",
            "--batch-size", "2",
            "--kmeans-init-batches", "100",
            "--kmeans-max-vectors", "8192",
        ],
    )
    with pytest.raises(SystemExit):
        parse_args()

def test_kmeans_initializer_reports_insufficient_calibration_vectors() -> None:
    from torch.utils.data import DataLoader

    from scripts.train_ncm_tokenizer import initialize_codebooks_from_data

    config = tiny_config()
    model = NCMTokenizer(config)
    token_batches = torch.randint(
        1, config.vocab_size, (2, config.context_length)
    )
    loader = DataLoader(token_batches, batch_size=2, shuffle=False)

    with pytest.raises(RuntimeError, match="Insufficient calibration vectors"):
        initialize_codebooks_from_data(
            model,
            loader,
            torch.device("cpu"),
            amp_enabled=False,
            max_batches=1,
            max_vectors=64,
            kmeans_iters=1,
        )



def test_final_prefix_auxiliary_ce_is_added_for_truncated_prefix_only() -> None:
    from scripts.train_ncm_tokenizer import (
        compute_reconstruction_objective,
        reconstruction_loss,
    )

    model = NCMTokenizer(tiny_config(fine_drop_prob=0.0)).train()
    ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]])
    mask = ids.ne(0)
    output = model(ids, mask, selected_levels=2)

    total, selected_ce, final_ce = compute_reconstruction_objective(
        model, output, ids, mask, 0, final_prefix_ce_weight=1.0
    )
    expected_final_ce = reconstruction_loss(
        model.decoder(output.latent_prefixes[-1], ~mask), ids, 0
    )

    assert final_ce is not None
    torch.testing.assert_close(final_ce, expected_final_ce)
    torch.testing.assert_close(total, selected_ce + expected_final_ce)
    total.backward()
    assert model.quantizer.quant_resi[-1].conv.weight.grad is not None


def test_final_prefix_auxiliary_ce_does_not_double_count_full_prefix() -> None:
    from scripts.train_ncm_tokenizer import compute_reconstruction_objective

    model = NCMTokenizer(tiny_config(fine_drop_prob=0.0)).train()
    ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]])
    mask = ids.ne(0)
    output = model(ids, mask, selected_levels=model.config.num_levels)

    total, selected_ce, final_ce = compute_reconstruction_objective(
        model, output, ids, mask, 0, final_prefix_ce_weight=1.0
    )

    assert final_ce is None
    torch.testing.assert_close(total, selected_ce)


def test_train_cli_exposes_adam_betas_and_final_prefix_loss(monkeypatch) -> None:
    import sys

    from scripts.train_ncm_tokenizer import parse_args

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_ncm_tokenizer.py",
            "--adam-beta1", "0.9",
            "--adam-beta2", "0.95",
            "--final-prefix-ce-weight", "1.0",
        ],
    )
    args = parse_args()
    assert args.adam_beta1 == pytest.approx(0.9)
    assert args.adam_beta2 == pytest.approx(0.95)
    assert args.final_prefix_ce_weight == pytest.approx(1.0)


def test_qk_norm_decoder_attention_is_finite_and_trainable() -> None:
    config = tiny_config(use_qk_norm=True)
    model = NCMTokenizer(config).train()
    ids = torch.tensor(
        [[2, 3, 4, 5, 6, 7, 8, 9], [4, 5, 6, 7, 8, 9, 0, 0]],
        dtype=torch.long,
    )
    mask = ids.ne(config.pad_token_id)

    output = model(ids, mask, selected_levels=config.num_levels)
    loss = F.cross_entropy(
        output.logits.float().reshape(-1, config.vocab_size),
        ids.reshape(-1),
        ignore_index=config.pad_token_id,
    ) + output.commitment_loss
    loss.backward()

    attention = model.decoder.blocks[0].attention
    assert torch.isfinite(output.logits).all()
    assert attention.query_norm.weight.grad is not None
    assert attention.key_norm.weight.grad is not None
    assert attention.qkv_projection.weight.grad is not None
    assert torch.isfinite(attention.query_norm.weight.grad).all()
    assert torch.isfinite(attention.key_norm.weight.grad).all()


def test_qk_norm_handles_all_padding_rows() -> None:
    model = NCMTokenizer(tiny_config(use_qk_norm=True)).eval()
    ids = torch.zeros((1, 8), dtype=torch.long)
    with torch.inference_mode():
        output = model(ids)
    assert torch.isfinite(output.logits).all()


def test_old_config_defaults_to_legacy_attention() -> None:
    values = tiny_config().to_dict()
    values.pop("use_qk_norm")
    restored = NCMTokenizerConfig.from_dict(values)
    assert restored.use_qk_norm is False


def test_train_cli_exposes_qk_norm(monkeypatch) -> None:
    import sys

    from scripts.train_ncm_tokenizer import make_config, parse_args

    monkeypatch.setattr(
        sys, "argv", ["train_ncm_tokenizer.py", "--use-qk-norm"]
    )
    args = parse_args()
    config = make_config(args, vocab_size=97, pad_id=0)
    assert config.use_qk_norm is True


def test_qk_norm_attention_preserves_bf16_dtype_under_autocast() -> None:
    from cdlm.ncm_tokenizer.model import QKNormSelfAttention, RMSNorm

    norm = RMSNorm(8)
    bf16_values = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    assert norm(bf16_values).dtype == torch.bfloat16

    attention = QKNormSelfAttention(
        embed_dim=32, num_heads=4, dropout=0.0
    ).eval()
    values = torch.randn(2, 8, 32)
    padding_mask = torch.tensor(
        [[False, False, False, False, False, False, False, False],
         [False, False, False, False, True, True, True, True]],
        dtype=torch.bool,
    )
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        result = attention(values, padding_mask)
    assert result.dtype == torch.bfloat16
    assert torch.isfinite(result).all()


def test_step_budget_can_stop_early_without_shortening_lr_schedule() -> None:
    from scripts.train_ncm_tokenizer import resolve_step_budgets

    assert resolve_step_budgets(
        planned_steps=21_490,
        max_steps=15_000,
        schedule_steps=100_000,
    ) == (15_000, 100_000)
    assert resolve_step_budgets(
        planned_steps=21_490,
        max_steps=15_000,
        schedule_steps=0,
    ) == (15_000, 15_000)
    with pytest.raises(ValueError, match="at least the resolved"):
        resolve_step_budgets(
            planned_steps=21_490,
            max_steps=15_000,
            schedule_steps=10_000,
        )


def test_train_cli_accepts_independent_schedule_horizon(monkeypatch) -> None:
    import sys

    from scripts.train_ncm_tokenizer import parse_args

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_ncm_tokenizer.py",
            "--max-steps", "15000",
            "--schedule-steps", "100000",
        ],
    )
    args = parse_args()
    assert args.max_steps == 15_000
    assert args.schedule_steps == 100_000
