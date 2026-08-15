import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "context_aware_wl"))

from run_clustered_context_aware_gnn import aligned_kernel, chamfer_kernel  # noqa: E402


def toy_subgraphs():
    subgraphs = np.asarray(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.0, 1.0], [1.0, 0.0]],
        ],
        dtype=np.float32,
    )
    masses = np.asarray(
        [[0.8, 0.2], [0.7, 0.3], [0.2, 0.8]],
        dtype=np.float32,
    )
    return subgraphs, masses


def assert_kernel(K):
    assert K.shape == (3, 3)
    np.testing.assert_allclose(K, K.T, atol=1.0e-6)
    np.testing.assert_allclose(np.diag(K), 1.0, atol=1.0e-6)
    assert np.all(K >= 0.0)
    assert np.all(K <= 1.0)


def test_aligned_cluster_kernels_are_valid_and_preserve_matching_signal():
    subgraphs, masses = toy_subgraphs()
    for method in ("bhatt", "min", "overlap", "rbf05"):
        K = aligned_kernel(subgraphs, masses, method)
        assert_kernel(K)
        assert K[0, 1] > K[0, 2]


def test_chamfer_kernel_is_valid_and_permutation_tolerant():
    subgraphs, masses = toy_subgraphs()
    K = chamfer_kernel(subgraphs, masses, block_size=2)
    assert_kernel(K)
    assert K[0, 2] > 0.9
