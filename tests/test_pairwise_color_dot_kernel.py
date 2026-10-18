from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "context_aware_wl"))

from run_context_aware_small3 import pairwise_color_dot_kernel  # noqa: E402


def _manual_kernel(tokens, weights, transform):
    count = len(tokens)
    raw = np.zeros((count, count), dtype=np.float64)
    for i in range(count):
        for j in range(count):
            for a, wa in zip(tokens[i].numpy(), weights[i].numpy()):
                for b, wb in zip(tokens[j].numpy(), weights[j].numpy()):
                    raw[i, j] += float(wa * wb) * transform(float(np.dot(a, b)))
    diag = np.sqrt(np.clip(np.diag(raw), 1.0e-12, None))
    return raw / diag[:, None] / diag[None, :]


def test_pairwise_color_dot_feature_maps_match_explicit_all_pairs():
    tokens = [
        torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        torch.tensor([[math.sqrt(0.5), math.sqrt(0.5)], [-1.0, 0.0]]),
    ]
    weights = [torch.tensor([2.0, 1.0]), torch.tensor([1.5, 0.5])]
    transforms = {
        "pair_linear": lambda value: value,
        "pair_shifted_linear": lambda value: (1.0 + value) / 2.0,
        "pair_shifted_quadratic": lambda value: ((1.0 + value) / 2.0) ** 2,
        "pair_squared": lambda value: value**2,
    }
    for mode, transform in transforms.items():
        actual, _ = pairwise_color_dot_kernel(tokens, weights, mode=mode)
        expected = _manual_kernel(tokens, weights, transform)
        np.testing.assert_allclose(actual.numpy(), expected, atol=2.0e-6, rtol=2.0e-6)


def test_pair_linear_equals_normalized_weighted_graph_sum():
    generator = torch.Generator().manual_seed(71)
    tokens = [torch.nn.functional.normalize(torch.randn((size, 5), generator=generator), dim=-1) for size in (3, 4, 2)]
    weights = [torch.rand(size, generator=generator) + 0.1 for size in (3, 4, 2)]
    actual, _ = pairwise_color_dot_kernel(tokens, weights, mode="pair_linear")
    graph_sum = torch.stack([(weight[:, None] * token).sum(0) for token, weight in zip(tokens, weights)])
    graph_sum = torch.nn.functional.normalize(graph_sum, dim=-1)
    expected = graph_sum @ graph_sum.t()
    expected.fill_diagonal_(1.0)
    torch.testing.assert_close(actual, expected)
