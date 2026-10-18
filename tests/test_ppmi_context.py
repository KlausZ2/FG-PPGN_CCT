from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
CONTEXT_DIR = ROOT / "context_aware_wl"
sys.path.insert(0, str(CONTEXT_DIR))

from run_ppmi_context_aware_gnn import (  # noqa: E402
    build_or_load_exhaustive_ppmi_pairs,
    build_ppmi_statistics,
    ppmi_for_pairs,
    train_exhaustive_ppmi_color_embeddings,
    train_ppmi_color_embeddings,
)


def toy_graphs():
    # One three-color graph and two two-color graphs.  Under the conditional
    # event model, (0,1) and (0,2) have positive PMI while (1,2) has negative
    # PMI and must be clipped to zero.
    graph_ids = [
        np.asarray([0, 1, 2]),
        np.asarray([0, 1]),
        np.asarray([0, 2]),
    ]
    graph_weights = [
        np.asarray([1, 1, 1], dtype=np.float32),
        np.asarray([1, 1], dtype=np.float32),
        np.asarray([1, 1], dtype=np.float32),
    ]
    total_counts = np.asarray([3, 2, 2], dtype=np.float32)
    return graph_ids, graph_weights, total_counts


def test_ppmi_matches_conditional_distinct_pair_formula():
    graph_ids, graph_weights, _ = toy_graphs()
    stats = build_ppmi_statistics(graph_ids, graph_weights, num_colors=3)
    values = ppmi_for_pairs(
        stats,
        np.asarray([0, 0, 1, 1, 0]),
        np.asarray([1, 2, 2, 0, 0]),
    )

    expected_positive = math.log2(1.8)
    np.testing.assert_allclose(values[:2], expected_positive, rtol=1.0e-7)
    assert values[2] == 0.0  # negative PMI is clipped
    assert values[3] == values[0]  # symmetric
    assert values[4] == 0.0  # self-pairs are outside the event space
    assert stats.eligible_graphs == 3
    assert stats.total_event_mass == 3.0


def test_ppmi_is_invariant_to_per_graph_count_scale():
    graph_ids, graph_weights, _ = toy_graphs()
    scaled_weights = [weights * scale for weights, scale in zip(graph_weights, [7, 3, 11])]
    original = build_ppmi_statistics(graph_ids, graph_weights, num_colors=3)
    scaled = build_ppmi_statistics(graph_ids, scaled_weights, num_colors=3)
    left = np.asarray([0, 0, 1])
    right = np.asarray([1, 2, 2])
    np.testing.assert_allclose(
        ppmi_for_pairs(original, left, right),
        ppmi_for_pairs(scaled, left, right),
        rtol=0,
        atol=1.0e-12,
    )


def test_ppmi_training_is_finite_and_filters_nonpositive_pairs():
    graph_ids, graph_weights, total_counts = toy_graphs()
    embedding, metadata = train_ppmi_color_embeddings(
        graph_ids,
        graph_weights,
        total_counts,
        dim=8,
        epochs=3,
        samples_per_graph=64,
        negative_samples=2,
        batch_size=64,
        lr=0.01,
        temperature=1.0,
        weight_decay=0.0,
        seed=123,
        device=torch.device("cpu"),
        init_mode="normal",
    )
    assert torch.isfinite(embedding).all()
    assert np.isfinite(metadata["final_loss"])
    assert metadata["training_objective"] == "ppmi_resampled_positive_sgns"
    assert metadata["ppmi_positive_source_pairs"] > 0
    assert metadata["ppmi_zero_source_pairs"] > 0
    assert metadata["positive_pairs_sampled"] == metadata["raw_cooccur_pairs_sampled"]
    torch.testing.assert_close(
        torch.linalg.vector_norm(embedding, dim=1),
        torch.ones(embedding.size(0)),
        rtol=1.0e-6,
        atol=1.0e-6,
    )


def test_invalid_graph_inputs_are_rejected():
    with np.testing.assert_raises(ValueError):
        build_ppmi_statistics(
            [np.asarray([0, 1])],
            [np.asarray([1.0])],
            num_colors=2,
        )


def test_exhaustive_pair_cache_and_threshold_training(tmp_path):
    graph_ids, graph_weights, total_counts = toy_graphs()
    table = build_or_load_exhaustive_ppmi_pairs(
        graph_ids,
        graph_weights,
        num_colors=3,
        cache_root=tmp_path,
    )
    # Only (0,1) and (0,2) have positive PPMI in this toy family.
    assert table.ppmi.size == 2
    assert table.metadata["all_supported_unordered_pairs"] == 3
    assert table.metadata["positive_ppmi_unordered_pairs"] == 2

    embedding, metadata = train_exhaustive_ppmi_color_embeddings(
        graph_ids,
        graph_weights,
        total_counts,
        dim=8,
        epochs=2,
        samples_per_graph=64,
        negative_samples=2,
        batch_size=1,
        lr=0.01,
        temperature=1.0,
        weight_decay=0.0,
        seed=123,
        device=torch.device("cpu"),
        init_mode="normal",
        ppmi_power=1.0,
        ppmi_threshold=0.5,
        ppmi_cache_dir=tmp_path,
    )
    assert torch.isfinite(embedding).all()
    assert metadata["training_objective"] == "exhaustive_ppmi_weighted_positive_sgns"
    assert metadata["unique_pairs_processed_per_epoch"] == 2
    assert metadata["positive_pairs_processed_total"] == 4
    assert metadata["optimizer_steps"] == 4
