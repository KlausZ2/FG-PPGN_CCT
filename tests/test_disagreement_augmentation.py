import sys
from pathlib import Path

import torch
from torch_geometric.data import Batch, Data


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from disagreement_augmentation import (  # noqa: E402
    OPERATIONS,
    disagreement_soft_target_loss,
    generate_disagreement_candidates,
    normalized_graph_distance,
    perturb_graph,
)


def make_graph(offset: float = 0.0) -> Data:
    return Data(
        x=torch.tensor([[1.0 + offset, 0.0], [0.0, 1.0], [1.0, 0.0]]),
        edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long),
        edge_attr=torch.ones((4, 1)),
        y=torch.tensor([0]),
    )


def test_perturbations_preserve_input_and_produce_bounded_distance():
    torch.manual_seed(4)
    original = make_graph()
    original_edges = original.edge_index.clone()
    original_x = original.x.clone()
    for operation in OPERATIONS:
        candidate = perturb_graph(original, operation, 0.5)
        distance = normalized_graph_distance(original, candidate)
        assert 0.0 <= distance <= 1.0
        assert candidate.num_nodes == original.num_nodes
        assert candidate.edge_attr.size(0) == candidate.edge_index.size(1)
    assert torch.equal(original.edge_index, original_edges)
    assert torch.equal(original.x, original_x)


def test_candidate_pool_has_candidate_major_shape_and_all_operations():
    torch.manual_seed(9)
    batch = Batch.from_data_list([make_graph(), make_graph(0.2)])
    candidates = generate_disagreement_candidates(
        batch,
        num_candidates=4,
        min_strength=0.2,
        max_strength=0.4,
    )
    assert candidates.metric_distances.shape == (4, 2)
    assert candidates.batch.num_graphs == 8
    assert set(candidates.operations) == set(OPERATIONS)
    assert torch.all((candidates.metric_distances >= 0) & (candidates.metric_distances <= 1))


def test_feature_noise_metric_scale_tracks_changed_node_fraction():
    torch.manual_seed(12)
    original = Data(
        x=torch.eye(20),
        edge_index=torch.empty((2, 0), dtype=torch.long),
    )
    candidate = perturb_graph(original, "feature_noise", 0.25)
    distance = normalized_graph_distance(original, candidate)
    assert 0.0 < distance < 0.25


def test_edge_edit_does_not_slice_node_features_when_edge_and_node_counts_match():
    graph = Data(
        x=torch.eye(3),
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long),
        edge_attr=torch.ones((3, 1)),
    )
    candidate = perturb_graph(graph, "edge_drop", 0.4)
    assert candidate.x.shape == graph.x.shape
    assert candidate.num_nodes == graph.num_nodes
    assert candidate.edge_attr.size(0) == candidate.edge_index.size(1)


def test_disagreement_selection_covers_hard_negative_and_positive_ends():
    original = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    # Candidate-major order. Graph 0's structurally far/embedded-close sample
    # is candidate 0; graph 1's structurally close/embedded-far sample is 1.
    candidate = torch.tensor(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
        ]
    )
    metric = torch.tensor([[1.0, 0.8], [0.9, 0.0]])
    loss, metrics = disagreement_soft_target_loss(
        original,
        candidate,
        metric,
        metric_temperature=0.25,
    )
    assert loss.item() > 0
    assert metrics["disagreement_augmentation_hard_negative_fraction"] == 0.5
    assert metrics["disagreement_augmentation_hard_positive_fraction"] == 0.5
    assert metrics["disagreement_augmentation_generated_count"] == 4.0
    assert metrics["disagreement_augmentation_selected_count"] == 2.0
    assert metrics["disagreement_augmentation_hard_negative_count"] == 1.0
    assert metrics["disagreement_augmentation_hard_positive_count"] == 1.0
