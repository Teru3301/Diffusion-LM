from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cdlm.ncm_tokenizer import NCMTokenizer, NCMTokenizerConfig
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
    )
    assert 0.0 <= stage1_metrics["val_token_accuracy"] <= 1.0
    assert 0.0 <= stage1_metrics["val_sequence_accuracy"] <= 1.0
    stage1_checkpoint = torch.load(stage1_path, map_location="cpu", weights_only=True)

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
    assert (tmp_path / "run" / "stage2" / "checkpoints" / "best.pt").is_file()
    assert (tmp_path / "run" / "stage2" / "checkpoints" / "latest.pt").is_file()
