import torch
from pathlib import Path

from scripts.train_merge_srm import make_contiguous_pairs, parse_args


def test_stage_a_pair_generator_splits_into_adjacent_nonempty_prefix_and_suffix():
    targets = torch.tensor([
        [1, 10, 11, 12, 2, 0],
        [1, 20, 21, 2, 0, 0],
    ])

    left, right, left_mask, right_mask, target_mask = make_contiguous_pairs(
        targets, 0, deterministic=True
    )

    for row in range(targets.shape[0]):
        source = targets[row][target_mask[row]]
        first = left[row][left_mask[row]]
        second = right[row][right_mask[row]]
        assert first.numel() >= 2
        assert second.numel() >= 2
        assert torch.equal(torch.cat((first, second)), source)
        assert first[0].item() == 1
        assert second[-1].item() == 2


def test_stage_a_random_boundary_never_adds_overlap_or_gap():
    targets = torch.tensor([
        [1, 10, 11, 12, 13, 14, 2, 0],
        [1, 20, 21, 22, 23, 24, 2, 0],
        [1, 30, 31, 32, 33, 2, 0, 0],
    ])
    generator = torch.Generator().manual_seed(1234)

    left, right, left_mask, right_mask, target_mask = make_contiguous_pairs(
        targets, 0, deterministic=False, generator=generator
    )

    for row in range(targets.shape[0]):
        source = targets[row][target_mask[row]]
        first = left[row][left_mask[row]]
        second = right[row][right_mask[row]]
        assert torch.equal(torch.cat((first, second)), source)
        assert first.numel() >= 2
        assert second.numel() >= 2


def test_stage_a_v3_defaults_to_a_separate_evaluation_directory():
    args = parse_args(["--tokenizer-checkpoint", "unused-tokenizer.pt"])
    assert args.run_dir == Path("runs/merge-srm-stage-a-v3")
    # Retain old command-line compatibility without implying optimization.
    assert args.steps == 2000
