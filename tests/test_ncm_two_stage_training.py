from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cdlm.ncm_tokenizer import NCMTokenizer, NCMTokenizerConfig
from cdlm.ncm_tokenizer.gaussian import (
    GaussianMomentAccumulator,
    gaussian_moment_regularizer,
)
from scripts.train_ncm_two_stage import (
    ContinuousAutoencoder,
    initialize_codebooks_from_data,
    parse_args,
    evaluate_continuous,
    train_stage1,
    train_stage2,
    transfer_continuous_weights,
)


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
        "codebook_sizes": (2, 2, 2, 2),
        "commitment_cost": 0.25,
        "ema_decay": 0.9,
        "restart_threshold": 0.0,
        "fine_drop_prob": 0.0,
        "fine_drop_min_keep": 1,
        "learned_l1_sampling": False,
        "pad_token_id": 0,
    }
    values.update(overrides)
    return NCMTokenizerConfig(**values)


def tiny_rows() -> torch.Tensor:
    return torch.tensor(
        [
            [2, 3, 4, 5, 6, 7, 8, 9],
            [4, 5, 6, 7, 8, 9, 10, 11],
            [6, 7, 8, 9, 10, 11, 12, 13],
            [8, 9, 10, 11, 12, 13, 14, 15],
        ],
        dtype=torch.long,
    )


def test_continuous_autoencoder_has_no_quantizer_and_returns_dense_latents() -> None:
    config = tiny_config()
    model = ContinuousAutoencoder(config).eval()
    logits, latents = model(tiny_rows()[:2], torch.ones((2, 8), dtype=torch.bool))

    assert not hasattr(model, "quantizer")
    assert logits.shape == (2, 8, config.vocab_size)
    assert latents.shape == (2, 8, config.embed_dim)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(latents).all()


def test_stage1_weights_transfer_strictly_into_stage2_tokenizer() -> None:
    config = tiny_config()
    source = ContinuousAutoencoder(config)
    target = NCMTokenizer(config)
    checkpoint = {
        "stage": "continuous",
        "config": config.to_dict(),
        "encoder": source.encoder.state_dict(),
        "decoder": source.decoder.state_dict(),
    }

    transfer_continuous_weights(checkpoint, target)

    for name, value in source.encoder.state_dict().items():
        torch.testing.assert_close(target.encoder.state_dict()[name], value)
    for name, value in source.decoder.state_dict().items():
        torch.testing.assert_close(target.decoder.state_dict()[name], value)


def test_legacy_stage1_checkpoint_transfers_to_normalized_stage2_quantizer() -> None:
    source_config = tiny_config()
    target_config = tiny_config(
        learned_l1_cascade_norm=True,
        learned_l1_cascade_norm_final=True,
    )
    source = ContinuousAutoencoder(source_config)
    target = NCMTokenizer(target_config)
    legacy_config = source_config.to_dict()
    legacy_config.pop("learned_l1_cascade_norm")
    legacy_config.pop("learned_l1_cascade_norm_final")
    checkpoint = {
        "stage": "continuous",
        "config": legacy_config,
        "encoder": source.encoder.state_dict(),
        "decoder": source.decoder.state_dict(),
    }

    transfer_continuous_weights(checkpoint, target)

    for name, value in source.encoder.state_dict().items():
        torch.testing.assert_close(target.encoder.state_dict()[name], value)
    for name, value in source.decoder.state_dict().items():
        torch.testing.assert_close(target.decoder.state_dict()[name], value)
    assert target.config.learned_l1_cascade_norm is True
    assert target.config.learned_l1_cascade_norm_final is True


def test_stage1_transfer_rejects_mismatched_configuration() -> None:
    source_config = tiny_config()
    target_config = tiny_config(embed_dim=64, n_heads=4, pre_quant_groupnorm=8)
    source = ContinuousAutoencoder(source_config)
    target = NCMTokenizer(target_config)
    checkpoint = {
        "stage": "continuous",
        "config": source_config.to_dict(),
        "encoder": source.encoder.state_dict(),
        "decoder": source.decoder.state_dict(),
    }

    try:
        transfer_continuous_weights(checkpoint, target)
    except ValueError as exc:
        assert "configuration differs" in str(exc)
    else:
        raise AssertionError("mismatched stage-1 checkpoint must be rejected")


def test_d384_defaults_retain_the_ncm128_experiment_shape() -> None:
    args = parse_args([])
    assert args.context_length == 128
    assert args.embed_dim == 384
    assert args.n_heads == 8
    assert args.levels == (1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128)
    assert args.codebook_size == 4096
    assert args.stage1_steps == 15_000
    assert args.stage2_steps == 30_000
    assert args.stage1_gaussian_mean_weight == 0.0
    assert args.stage1_gaussian_variance_weight == 0.0
    assert args.stage1_gaussian_correlation_weight == 0.0
    assert args.stage1_gaussian_ramp_steps == 2_000
    assert args.gaussian_final_weight == 0.0
    assert args.gaussian_residual_weight == 0.0
    assert args.gaussian_ramp_steps == 2_000
    assert args.learned_l1_cascade_norm is True
    assert args.learned_l1_cascade_norm_final is True
    args_without_both_norms = parse_args([
        "--no-learned-l1-cascade-norm",
        "--no-learned-l1-cascade-norm-final",
    ])
    from scripts.train_ncm_tokenizer import make_config
    norm_config = make_config(args, vocab_size=97, pad_id=0)
    assert norm_config.learned_l1_cascade_norm is True
    assert norm_config.learned_l1_cascade_norm_final is True
    plain_config = make_config(args_without_both_norms, vocab_size=97, pad_id=0)
    assert plain_config.learned_l1_cascade_norm is False
    assert plain_config.learned_l1_cascade_norm_final is False
    assert args.stage1_checkpoint is None
    assert not args.stage1_only
    assert not args.stage1_gaussian_diagnostics

    stage1_only = parse_args(["--stage1-only"])
    assert stage1_only.stage1_only

    reused = parse_args(["--stage1-checkpoint", "runs/existing/stage1/checkpoints/best.pt"])
    assert str(reused.stage1_checkpoint) == (
        "runs/existing/stage1/checkpoints/best.pt"
    )


def test_gaussian_moment_regularizer_masks_padding_and_backpropagates() -> None:
    torch.manual_seed(19)
    vectors = torch.randn(4, 5, 8, requires_grad=True)
    valid_mask = torch.tensor(
        [
            [True, True, True, False, False],
            [True, True, False, False, False],
            [True, True, True, True, False],
            [True, False, False, False, False],
        ]
    )
    with torch.no_grad():
        vectors[~valid_mask] = 1000.0

    loss, stats = gaussian_moment_regularizer(vectors, valid_mask)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in stats.values())
    loss.backward()

    assert vectors.grad is not None
    assert torch.isfinite(vectors.grad).all()
    assert torch.count_nonzero(vectors.grad[~valid_mask]) == 0
    assert torch.count_nonzero(vectors.grad[valid_mask]) > 0


def test_gaussian_moment_components_support_independent_ablations() -> None:
    torch.manual_seed(27)
    vectors = torch.randn(5, 6, 12) + 0.4
    valid_mask = torch.ones(5, 6, dtype=torch.bool)

    mean_only, mean_stats = gaussian_moment_regularizer(
        vectors,
        valid_mask,
        mean_weight=1.0,
        variance_weight=0.0,
        correlation_weight=0.0,
    )
    variance_only, variance_stats = gaussian_moment_regularizer(
        vectors,
        valid_mask,
        mean_weight=0.0,
        variance_weight=1.0,
        correlation_weight=0.0,
    )
    decorrelation_only, correlation_stats = gaussian_moment_regularizer(
        vectors,
        valid_mask,
        mean_weight=0.0,
        variance_weight=0.0,
        correlation_weight=1.0,
    )
    combined, combined_stats = gaussian_moment_regularizer(vectors, valid_mask)

    torch.testing.assert_close(mean_only, mean_stats["mean_loss"])
    torch.testing.assert_close(variance_only, variance_stats["variance_loss"])
    torch.testing.assert_close(
        decorrelation_only, correlation_stats["correlation_loss"]
    )
    torch.testing.assert_close(
        combined,
        mean_stats["mean_loss"]
        + variance_stats["variance_loss"]
        + correlation_stats["correlation_loss"],
    )
    torch.testing.assert_close(combined, combined_stats["moment_loss"])


def test_gaussian_moment_accumulator_matches_batch_statistics() -> None:
    torch.manual_seed(23)
    vectors = torch.randn(6, 4, 12)
    valid_mask = torch.rand(6, 4) > 0.25
    loss, stats = gaussian_moment_regularizer(vectors, valid_mask)

    accumulator = GaussianMomentAccumulator(embed_dim=12)
    accumulator.update(vectors[:2], valid_mask[:2])
    accumulator.update(vectors[2:], valid_mask[2:])
    aggregated = accumulator.compute()

    assert aggregated["count"] == float(valid_mask.sum().item())
    torch.testing.assert_close(
        torch.tensor(aggregated["moment_loss"]),
        loss.detach(),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        torch.tensor(aggregated["variance_loss"]),
        stats["variance_loss"].detach(),
        rtol=1e-5,
        atol=1e-6,
    )


def test_gaussian_residual_scale_is_level_specific() -> None:
    torch.manual_seed(29)
    residual = 3.0 * torch.randn(3, 5, 10)
    _, stats = gaussian_moment_regularizer(residual, preserve_scale=True)

    assert stats["target_variance"] > 5.0
    assert stats["target_variance"] < 15.0


def test_quantizer_exposes_final_and_residual_straight_through_paths() -> None:
    torch.manual_seed(31)
    config = tiny_config()
    model = NCMTokenizer(config).train()
    input_ids = tiny_rows()[:2]
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)

    output = model(
        input_ids,
        attention_mask,
        selected_levels=1,
        collect_residuals=True,
    )

    assert output.z_hat.shape == (2, 8, config.embed_dim)
    assert output.z_hat_st.shape == output.z_hat.shape
    torch.testing.assert_close(
        output.z_hat_st.detach(),
        output.z_hat.detach().to(output.z_hat_st.dtype),
    )
    assert len(output.residual_inputs) == config.num_levels
    for level_length, residual in zip(config.levels, output.residual_inputs):
        assert residual.shape == (2, level_length, config.embed_dim)

    final_loss, _ = gaussian_moment_regularizer(
        output.z_hat_st, attention_mask
    )
    residual_loss = torch.stack(
        [
            gaussian_moment_regularizer(
                residual,
                model.quantizer._resize_valid_mask(attention_mask, level_length),
                preserve_scale=True,
            )[0]
            for residual, level_length in zip(
                output.residual_inputs, config.levels
            )
        ]
    ).mean()
    (final_loss + residual_loss).backward()

    encoder_gradient = model.encoder.token_embedding.weight.grad
    assert encoder_gradient is not None
    assert torch.isfinite(encoder_gradient).all()
    assert encoder_gradient.abs().sum() > 0

    residual_transform_gradient = model.quantizer.quant_resi[0].conv.weight.grad
    assert residual_transform_gradient is not None
    assert torch.isfinite(residual_transform_gradient).all()
    assert residual_transform_gradient.abs().sum() > 0


def test_two_stage_trainers_smoke_on_cpu(tmp_path: Path) -> None:
    torch.manual_seed(7)
    config = tiny_config()
    rows = tiny_rows()
    loader = DataLoader(rows, batch_size=2, shuffle=False)
    metadata = {"sequence_length": 8, "vocab_size": config.vocab_size}
    device = torch.device("cpu")

    stage1_args = Namespace(
        run_dir=tmp_path / "run",
        stage1_learning_rate=3e-4,
        adam_beta1=0.9,
        adam_beta2=0.999,
        weight_decay=0.01,
        stage1_steps=1,
        stage1_warmup_steps=0,
        min_learning_rate=3e-5,
        grad_accum_steps=1,
        max_grad_norm=1.0,
        log_steps=1,
        eval_steps=1,
        eval_batches=0,
        save_steps=1,
        stage1_gaussian_mean_weight=0.05,
        stage1_gaussian_variance_weight=0.05,
        stage1_gaussian_correlation_weight=0.05,
        stage1_gaussian_ramp_steps=1,
        stage1_gaussian_diagnostics=True,
    )
    continuous = ContinuousAutoencoder(config)
    stage1_path = train_stage1(
        continuous,
        loader,
        loader,
        config=config,
        args=stage1_args,
        device=device,
        amp_enabled=False,
        data_metadata=metadata,
    )
    assert stage1_path.is_file()
    stage1_metrics = evaluate_continuous(
        continuous,
        loader,
        device,
        config.pad_token_id,
        amp_enabled=False,
        max_batches=0,
        include_gaussian_stats=True,
    )
    assert 0.0 <= stage1_metrics["val_token_accuracy"] <= 1.0
    assert stage1_metrics["val_gaussian_latents_count"] > 0
    assert stage1_metrics["val_gaussian_latents_moment_loss"] >= 0.0
    assert 0.0 <= stage1_metrics["val_sequence_accuracy"] <= 1.0
    stage1_checkpoint = torch.load(stage1_path, map_location="cpu", weights_only=True)
    assert stage1_checkpoint["gaussian_regularization"]["mean_weight"] == 0.05
    assert stage1_checkpoint["gaussian_regularization"]["variance_weight"] == 0.05
    assert stage1_checkpoint["gaussian_regularization"]["correlation_weight"] == 0.05

    stage1_records = [
        json.loads(line)
        for line in (tmp_path / "run" / "stage1" / "metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    stage1_train_record = next(
        record for record in stage1_records if record["event"] == "train"
    )
    assert stage1_train_record["train_gaussian_loss"] >= 0.0
    assert stage1_train_record["gaussian_ramp_factor"] == 1.0

    tokenizer = NCMTokenizer(config)
    transfer_continuous_weights(stage1_checkpoint, tokenizer)
    initialize_codebooks_from_data(
        tokenizer,
        loader,
        device,
        amp_enabled=False,
        max_batches=2,
        max_vectors=16,
        kmeans_iters=2,
    )

    stage2_args = Namespace(
        run_dir=tmp_path / "run",
        stage2_learning_rate=3e-4,
        adam_beta1=0.9,
        adam_beta2=0.999,
        weight_decay=0.01,
        stage2_schedule_steps=2,
        stage2_warmup_steps=0,
        min_learning_rate=3e-5,
        stage2_steps=1,
        grad_accum_steps=1,
        max_grad_norm=1.0,
        log_steps=1,
        eval_steps=1,
        eval_batches=0,
        save_steps=1,
        prefix_sampling_strategy="uniform",
        final_prefix_ce_weight=1.0,
        gaussian_final_weight=0.1,
        gaussian_residual_weight=0.05,
        gaussian_ramp_steps=1,
        seed=7,
        batch_size=2,
        kmeans_init_batches=1,
    )
    metrics = train_stage2(
        tokenizer,
        loader,
        loader,
        args=stage2_args,
        device=device,
        amp_enabled=False,
        data_metadata=metadata,
        stage1_checkpoint=stage1_path,
    )

    assert metrics["val_final_ce"] >= 0.0
    assert 0.0 <= metrics["val_final_token_accuracy"] <= 1.0
    assert 0.0 <= metrics["val_mean_prefix_token_accuracy"] <= 1.0
    expected_mean_accuracy = sum(
        metrics[f"level_{index}_token_accuracy"]
        for index in range(1, config.num_levels + 1)
    ) / config.num_levels
    assert abs(metrics["val_mean_prefix_token_accuracy"] - expected_mean_accuracy) < 1e-8
    assert metrics["val_gaussian_final_moment_loss"] >= 0.0
    assert metrics["val_gaussian_residual_l1_moment_loss"] >= 0.0
    assert metrics["val_gaussian_residual_l4_moment_loss"] >= 0.0
    training_record = (tmp_path / "run" / "stage2" / "metrics.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()[0]
    training_metrics = json.loads(training_record)
    assert training_metrics["train_gaussian_final_loss"] >= 0.0
    assert training_metrics["train_gaussian_residual_loss"] >= 0.0
    assert training_metrics["gaussian_ramp_factor"] == 1.0
    assert (tmp_path / "run" / "stage2" / "checkpoints" / "best.pt").is_file()
    assert (tmp_path / "run" / "stage2" / "checkpoints" / "latest.pt").is_file()
