from __future__ import annotations

import numpy as np

from molecule_gnn.preprocess import scaffold_disjoint_split


def test_scaffold_split_is_disjoint_balanced_and_deterministic() -> None:
    scaffolds = [f"s{i // 3}" for i in range(300)]
    labels = np.asarray([(i * 7) % 11 > 3 for i in range(300)], dtype=np.uint8)
    split_a, summary_a = scaffold_disjoint_split(scaffolds, labels, (0.8, 0.1, 0.1), 42)
    split_b, summary_b = scaffold_disjoint_split(scaffolds, labels, (0.8, 0.1, 0.1), 42)
    np.testing.assert_array_equal(split_a, split_b)
    assert summary_a == summary_b
    for scaffold in set(scaffolds):
        members = [idx for idx, value in enumerate(scaffolds) if value == scaffold]
        assert np.unique(split_a[members]).size == 1
    counts = np.bincount(split_a, minlength=3)
    assert np.all(np.abs(counts - np.asarray((240, 30, 30))) <= 3)
