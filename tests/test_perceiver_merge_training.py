import torch
from torch import nn

from cdlm.merge.perceiver import PerceiverMemoryMerge
from cdlm.merge.readout import MergeTextReadout
from scripts.train_merge_perceiver import (
    build_concat_baseline,
    collate_sentence_pairs,
    forward_batch,
    pack_sentence_row_indices,
    PackedSentenceChunkPairDataset,
)

def test_sentence_rows_are_packed_into_near_full_context_chunks():
    chunks = pack_sentence_row_indices(
        [64, 64, 64, 64, 64, 64, 20],
        context_length=128,
    )

    assert chunks == [[0, 1], [2, 3], [4, 5], [6]]
    assert [sum([64, 64, 64, 64, 64, 64, 20][i] for i in rows) for rows in chunks] == [
        128, 128, 128, 20
    ]


def test_sentence_packing_rejects_rows_longer_than_context():
    import pytest

    with pytest.raises(ValueError, match="invalid length"):
        pack_sentence_row_indices([32, 129], context_length=128)



def test_pair_collate_keeps_both_chunks_and_builds_a_2x_target():
    rows = [
        (torch.tensor([1, 2, 3]), torch.tensor([4, 5])),
        (torch.tensor([6, 7]), torch.tensor([8, 9, 10, 11])),
    ]
    left, right, target = collate_sentence_pairs(
        rows, pad_token_id=0, context_length=4
    )

    assert left.shape == (2, 4)
    assert right.shape == (2, 4)
    assert target.shape == (2, 8)
    assert torch.equal(target[0, :5], torch.tensor([1, 2, 3, 4, 5]))
    assert torch.equal(target[1, :6], torch.tensor([6, 7, 8, 9, 10, 11]))
    assert target[0, 5:].eq(0).all()


def test_concat_control_packs_two_sources_in_their_original_order():
    memory = torch.arange(2 * 4 * 3, dtype=torch.float32).view(2, 4, 3)
    chunk = memory + 100
    memory_mask = torch.tensor([
        [True, True, False, False],
        [True, True, True, False],
    ])
    chunk_mask = torch.tensor([
        [True, False, False, False],
        [True, True, False, False],
    ])

    combined, combined_mask = build_concat_baseline(
        memory, chunk, memory_mask, chunk_mask
    )

    assert combined.shape == (2, 8, 3)
    assert combined_mask.sum(dim=1).tolist() == [3, 5]
    assert torch.equal(combined[0, :2], memory[0, :2])
    assert torch.equal(combined[0, 2:3], chunk[0, :1])
    assert torch.equal(combined[1, :3], memory[1, :3])
    assert torch.equal(combined[1, 3:5], chunk[1, :2])


class ToyFrozenTokenizer:
    """Small deterministic stand-in for the frozen Fourier tokenizer API."""

    def __init__(self, vocab_size: int, embed_dim: int):
        self.embedding = nn.Embedding(vocab_size, embed_dim)

    def encode_latents(self, input_ids, attention_mask):
        latents = self.embedding(input_ids)
        latents = latents.masked_fill(~attention_mask.unsqueeze(-1), 0.0)
        return torch.zeros_like(input_ids), latents

    def quantize_latents(self, latents, attention_mask):
        quantized = latents.masked_fill(~attention_mask.unsqueeze(-1), 0.0)
        commitment = (
            quantized.float().square().sum()
            / attention_mask.sum().clamp_min(1)
            / latents.shape[-1]
        )
        indices = torch.zeros(
            *attention_mask.shape, 2, dtype=torch.long, device=latents.device
        )
        return quantized, indices, commitment


def test_training_forward_runs_with_two_max_length_inputs_and_pq_roundtrip():
    torch.manual_seed(301)
    batch, slots, dim, vocab = 2, 8, 32, 41
    tokenizer = ToyFrozenTokenizer(vocab, dim)
    merge = PerceiverMemoryMerge(
        embed_dim=dim,
        slots=slots,
        input_layers=1,
        perceiver_layers=1,
        num_heads=4,
        ffn_multiplier=2,
        dropout=0.0,
    )
    readout = MergeTextReadout(
        embed_dim=dim,
        vocab_size=vocab,
        max_output_length=2 * slots,
        num_layers=1,
        num_heads=4,
        ffn_multiplier=2,
        dropout=0.0,
    )

    left = torch.randint(1, vocab, (batch, slots))
    right = torch.randint(1, vocab, (batch, slots))
    targets = torch.cat((left, right), dim=1)

    outputs = forward_batch(
        tokenizer,
        merge,
        readout,
        left,
        right,
        targets,
        pad_token_id=0,
        device=torch.device("cpu"),
        amp_enabled=False,
        include_concat_baseline=True,
        concat_baseline_weight=0.25,
        commitment_weight=0.1,
    )

    assert outputs["logits"].shape == (batch, 2 * slots, vocab)
    assert outputs["baseline_logits"].shape == (batch, 2 * slots, vocab)
    assert outputs["indices"].shape == (batch, slots, 2)
    assert torch.isfinite(outputs["loss"])
    outputs["loss"].backward()
    assert merge.latent_queries.grad is not None
    assert merge.latent_queries.grad.abs().sum() > 0
    assert readout.target_queries.grad is not None


def test_sentence_packing_does_not_cross_article_boundaries():
    chunks = pack_sentence_row_indices(
        [64, 64, 64, 64],
        context_length=128,
        group_ids=[10, 20, 20, 20],
    )

    assert chunks == [[0], [1, 2], [3]]


def test_dataset_pairs_full_chunks_only_within_the_same_article(tmp_path):
    import numpy as np

    token_rows = [
        np.arange(1, 65, dtype=np.int32),
        np.arange(65, 129, dtype=np.int32),
        np.arange(129, 193, dtype=np.int32),
        np.arange(193, 257, dtype=np.int32),
        np.arange(257, 321, dtype=np.int32),
        np.arange(321, 385, dtype=np.int32),
    ]
    offsets = []
    flat = []
    offset = 0
    for row in token_rows:
        offsets.append((offset, len(row)))
        flat.append(row)
        offset += len(row)

    np.concatenate(flat).astype(np.int32).tofile(tmp_path / "train.bin")
    np.asarray(offsets, dtype=np.int64).tofile(tmp_path / "train.idx")
    np.asarray([10, 10, 10, 10, 20, 20], dtype=np.int64).tofile(tmp_path / "train.grp")

    dataset = PackedSentenceChunkPairDataset(
        tmp_path, "train", context_length=128
    )

    assert len(dataset) == 1
    left, right = dataset[0]
    assert left.numel() == 128
    assert right.numel() == 128
    assert torch.equal(left, torch.cat([torch.from_numpy(row).long() for row in token_rows[:2]]))
    assert torch.equal(right, torch.cat([torch.from_numpy(row).long() for row in token_rows[2:4]]))
