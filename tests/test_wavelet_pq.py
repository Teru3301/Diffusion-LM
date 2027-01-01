import torch
import torch.nn.functional as F

from cdlm.ncm_tokenizer.config import NCMTokenizerConfig
from cdlm.ncm_tokenizer.wavelet_pq import (
    ProductQuantizedBand,
    WaveletProductQuantizedAutoencoder,
)
from scripts.train_wavelet_pq_decoder_only import (
    learning_rate_scale,
    parse_args,
)
from scripts.evaluate_wavelet_pq_decoder_only import parse_args as parse_eval_args


def tiny_config():
    return NCMTokenizerConfig(
        vocab_size=32,
        context_length=16,
        embed_dim=16,
        n_heads=4,
        encoder_layers=0,
        decoder_layers=1,
        dropout=0.0,
        codebook_sizes=(16, 16),
        levels=(1, 16),
        commitment_cost=0.25,
        ema_decay=0.9,
        restart_threshold=0.0,
        pre_quant_groupnorm=8,
        pad_token_id=0,
    )


def test_product_quantized_band_returns_reconstructable_shapes():
    torch.manual_seed(10)
    band = ProductQuantizedBand(
        embed_dim=16, num_subspaces=4, codebook_size=8
    ).eval()
    values = torch.randn(2, 7, 16)
    valid = torch.tensor(
        [[True, True, True, True, True, True, True],
         [True, True, True, False, False, False, False]]
    )
    before = [book.ema_count.clone() for book in band.codebooks]

    quantized, indices, perplexities = band(values, valid)

    assert quantized.shape == values.shape
    assert indices.shape == (2, 7, 4)
    assert len(perplexities) == 4
    assert torch.count_nonzero(quantized[1, 3:]) == 0
    assert all(torch.equal(old, book.ema_count)
               for old, book in zip(before, band.codebooks))


def test_wavelet_pq_bits_per_sequence_match_product_code_budget():
    model = WaveletProductQuantizedAutoencoder(
        tiny_config(),
        wavelet_levels=2,
        num_subspaces=4,
        codebook_size=8,
    )
    # 16 positions * 4 subspaces * 3 bits per index.
    assert model.bits_per_sequence == 192
    assert len(model.codebooks) == 3 * 4


def test_decoder_only_path_trains_decoder_and_keeps_encoder_codebooks_frozen():
    torch.manual_seed(12)
    config = tiny_config()
    model = WaveletProductQuantizedAutoencoder(
        config,
        wavelet_levels=2,
        num_subspaces=4,
        codebook_size=8,
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.decoder.parameters():
        parameter.requires_grad_(True)
    model.encoder.eval()
    model.decoder.train()
    for band in model.band_quantizers:
        band.eval()

    tokens = torch.randint(1, config.vocab_size, (2, config.context_length))
    tokens[1, -3:] = config.pad_token_id
    valid = tokens.ne(config.pad_token_id)
    padding = ~valid
    before = [book.ema_count.clone() for book in model.codebooks]

    with torch.no_grad():
        features = model.encoder(tokens, padding)
        coefficients, masks = model.wavelet.analyze(features.float(), valid)
        quantized, indices, _ = model.quantize_coefficients(coefficients, masks)

    assert [item.shape[1] for item in coefficients] == [4, 4, 8]
    assert [tuple(item.shape[1:]) for item in indices] == [
        (4, 4), (4, 4), (8, 4)
    ]

    total_loss = 0.0
    for depth in range(1, model.num_bands + 1):
        latent = model.wavelet.synthesize(quantized, num_bands=depth)
        logits = model.decoder(latent, padding)
        loss = F.cross_entropy(
            logits.float().reshape(-1, config.vocab_size),
            tokens.reshape(-1),
            ignore_index=config.pad_token_id,
        ) / model.num_bands
        loss.backward()
        total_loss += float(loss.detach())

    assert total_loss > 0
    assert model.decoder.output_projection.weight.grad is not None
    assert all(parameter.grad is None for parameter in model.encoder.parameters())
    assert all(torch.equal(old, book.ema_count)
               for old, book in zip(before, model.codebooks))


def test_decoder_only_cli_defaults_and_schedule():
    args = parse_args([])
    assert args.steps == 10000
    assert args.schedule_steps == 10000
    assert args.num_subspaces == 8
    assert args.codebook_size == 256

    explicit = parse_args(["--steps", "6000", "--schedule-steps", "9000"])
    assert explicit.schedule_steps == 9000
    assert learning_rate_scale(
        9000, total_steps=9000, warmup_steps=500, min_ratio=0.1
    ) == 0.1



def test_wavelet_pq_evaluator_defaults_to_full_validation():
    args = parse_eval_args([
        "--checkpoint", "checkpoint.pt",
        "--output", "validation-full.json",
    ])
    assert args.max_batches == 0
