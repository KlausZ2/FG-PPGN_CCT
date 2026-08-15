from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
CONTEXT_DIR = ROOT / "context_aware_wl"
sys.path.insert(0, str(CONTEXT_DIR))

from run_triple_cooccur_context_aware_gnn import (  # noqa: E402
    sample_soft_wl_triples,
    three_color_joint_loss,
    train_pair_triple_color_embeddings,
)
from train_gin_gine_wl_node_labels import train_soft_wl_color_embeddings  # noqa: E402


def toy_counts():
    graph_ids = [np.asarray([0, 1, 2, 3]), np.asarray([1, 2, 4])]
    graph_weights = [np.asarray([5, 3, 2, 1], dtype=np.float32), np.asarray([2, 4, 3], dtype=np.float32)]
    total_counts = np.asarray([5, 5, 6, 1, 3], dtype=np.float32)
    return graph_ids, graph_weights, total_counts


def test_sampled_triples_are_distinct_and_reproducible():
    graph_ids, graph_weights, _ = toy_counts()
    left = sample_soft_wl_triples(graph_ids, graph_weights, samples_per_graph=100, rng=np.random.default_rng(7))
    right = sample_soft_wl_triples(graph_ids, graph_weights, samples_per_graph=100, rng=np.random.default_rng(7))
    assert all(np.array_equal(a, b) for a, b in zip(left, right))
    assert left[0].size > 0
    assert np.all(left[0] != left[1])
    assert np.all(left[0] != left[2])
    assert np.all(left[1] != left[2])


def test_joint_loss_rewards_compact_three_color_geometry():
    compact = nn.Embedding.from_pretrained(torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]))
    spread = nn.Embedding.from_pretrained(torch.tensor([[1.0, 0.0], [-0.5, 0.8660254], [-0.5, -0.8660254]]))
    ids = torch.tensor([0])
    compact_loss = three_color_joint_loss(compact, ids, ids + 1, ids + 2, temperature=0.5)
    spread_loss = three_color_joint_loss(spread, ids, ids + 1, ids + 2, temperature=0.5)
    assert float(compact_loss) < float(spread_loss)


def test_zero_weight_is_exact_historical_dispatch():
    graph_ids, graph_weights, total_counts = toy_counts()
    kwargs = dict(
        dim=8,
        epochs=2,
        samples_per_graph=8,
        negative_samples=2,
        batch_size=64,
        lr=0.01,
        temperature=1.0,
        weight_decay=1.0e-5,
        seed=123,
        device=torch.device("cpu"),
        init_mode="normal",
    )
    expected, _ = train_soft_wl_color_embeddings(graph_ids, graph_weights, total_counts, **kwargs)
    actual, metadata = train_pair_triple_color_embeddings(
        graph_ids,
        graph_weights,
        total_counts,
        **kwargs,
        triple_weight=0.0,
        triple_samples_per_graph=8,
        triple_temperature=0.5,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert metadata["training_objective"] == "historical_pair_only"
    assert metadata["positive_triples_sampled"] == 0


def test_more_triples_than_pairs_has_finite_loss():
    graph_ids, graph_weights, total_counts = toy_counts()
    embedding, metadata = train_pair_triple_color_embeddings(
        graph_ids,
        graph_weights,
        total_counts,
        dim=8,
        epochs=1,
        samples_per_graph=2,
        negative_samples=1,
        batch_size=2,
        lr=0.01,
        temperature=1.0,
        weight_decay=0.0,
        seed=99,
        device=torch.device("cpu"),
        init_mode="normal",
        triple_weight=0.5,
        triple_samples_per_graph=16,
        triple_temperature=0.5,
    )
    assert torch.isfinite(embedding).all()
    assert np.isfinite(metadata["final_loss"])
    assert metadata["positive_triples_sampled"] > metadata["positive_pairs_sampled"]
