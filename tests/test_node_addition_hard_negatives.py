import sys
from pathlib import Path

import torch
import pytest
from torch_geometric.data import Batch, Data
from torch_geometric.nn import global_mean_pool


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from node_addition_hard_negatives import (  # noqa: E402
    add_labeled_nodes,
    build_class_pair_wl_separability,
    build_node_label_sampling_table,
    compute_validation_gradient_reference,
    cross_class_node_addition_hard_negative_loss,
    generate_cross_class_node_addition_candidates,
    generate_node_addition_candidates,
    histogram_cosine,
    node_addition_hard_negative_loss,
    wl_histogram,
    wl2_histogram,
    wl2_histogram_similarity,
)


def make_graph(label: int, node_labels: list[int]) -> Data:
    x = torch.nn.functional.one_hot(torch.tensor(node_labels), num_classes=3).float()
    pairs = [(i, i + 1) for i in range(len(node_labels) - 1)]
    edge_index = torch.tensor(
        [(u, v) for u, v in pairs for (u, v) in ((u, v), (v, u))], dtype=torch.long
    ).t().contiguous()
    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=torch.ones((edge_index.size(1), 2)),
        y=torch.tensor([label]),
    )


def test_class_bias_increases_probability_of_class_specific_label():
    graphs = [make_graph(0, [0] * 20), make_graph(1, [1] * 20)]
    table = build_node_label_sampling_table(graphs, class_bias=0.8)
    class_zero = table.class_probabilities[0]
    template_to_id = {tuple(row.tolist()): i for i, row in enumerate(table.templates)}
    zero_id = template_to_id[(1.0, 0.0, 0.0)]
    one_id = template_to_id[(0.0, 1.0, 0.0)]
    assert class_zero[zero_id] > table.global_probabilities[zero_id]
    assert class_zero[zero_id] > class_zero[one_id]


def test_added_edge_ratio_and_attributes_are_consistent():
    torch.manual_seed(3)
    graph = make_graph(0, [0, 1, 0, 1, 0, 1])
    table = build_node_label_sampling_table([graph], class_bias=0.8)
    candidate, added_nodes, added_edges, actual_ratio = add_labeled_nodes(
        graph, edge_ratio=0.5, sampling_table=table
    )
    # Five original undirected edges -> round(2.5) == 2 added edges.
    assert added_nodes == 2
    assert added_edges == 2
    assert actual_ratio == 0.4
    assert candidate.num_nodes == graph.num_nodes + 2
    assert candidate.edge_attr.size(0) == candidate.edge_index.size(1)
    added = candidate.edge_index[:, graph.edge_index.size(1) :]
    assert torch.all((added[0] >= graph.num_nodes) | (added[1] >= graph.num_nodes))


def test_wl_similarity_detects_node_addition_and_candidate_shape():
    torch.manual_seed(4)
    graph0 = make_graph(0, [0, 1, 0, 1, 0, 1])
    graph1 = make_graph(1, [1, 2, 1, 2, 1, 2])
    table = build_node_label_sampling_table([graph0, graph1], class_bias=0.8)
    candidate, *_ = add_labeled_nodes(graph0, edge_ratio=0.5, sampling_table=table)
    similarity = histogram_cosine(wl_histogram(graph0, 2), wl_histogram(candidate, 2))
    assert 0.0 <= similarity < 1.0
    wl2_similarity = histogram_cosine(wl2_histogram(graph0, 1), wl2_histogram(candidate, 1))
    assert 0.0 <= wl2_similarity < 1.0
    cumulative_wl2_similarity = wl2_histogram_similarity(graph0, candidate, 1)
    assert 0.0 <= cumulative_wl2_similarity < 1.0

    batch = Batch.from_data_list([graph0, graph1])
    candidates = generate_node_addition_candidates(
        batch,
        sampling_table=table,
        class_informativeness=torch.tensor([0.2, 0.0]),
        class_wl_scalers=torch.tensor([[0.75, 0.25], [0.0, 0.0]]),
        informative_threshold=0.05,
        edge_ratio=0.5,
        num_candidates=3,
        wl_iterations=2,
        wl2_iterations=1,
        max_wl_candidates_per_anchor=1,
    )
    assert candidates is not None
    assert candidates.anchor_indices.tolist() == [0]
    assert candidates.batch.num_graphs == 3
    assert candidates.wl_similarities.shape == (3, 1)
    assert candidates.wl1_similarities.shape == (3, 1)
    assert candidates.wl2_similarities.shape == (3, 1)
    assert candidates.wl_evaluated[:, 0].tolist() == [True, False, False]
    assert torch.allclose(
        candidates.wl_similarities[0],
        0.75 * candidates.wl1_similarities[0]
        + 0.25 * candidates.wl2_similarities[0],
    )
    assert candidates.wl_similarities[1:, 0].tolist() == [1.0, 1.0]


def test_anchor_budget_is_fail_closed():
    torch.manual_seed(23)
    graphs = [
        make_graph(0, [0, 1, 0, 1]),
        make_graph(0, [1, 0, 1, 0]),
        make_graph(0, [0, 0, 1, 1]),
    ]
    batch = Batch.from_data_list(graphs)
    table = build_node_label_sampling_table(graphs, class_bias=0.8)
    candidates = generate_node_addition_candidates(
        batch,
        sampling_table=table,
        class_informativeness=torch.tensor([0.2]),
        class_wl_scalers=torch.tensor([[0.5, 0.5]]),
        informative_threshold=0.05,
        edge_ratio=0.5,
        num_candidates=3,
        wl_iterations=2,
        wl2_iterations=1,
        max_wl_candidates_per_anchor=1,
        max_wl_anchors_per_batch=1,
    )
    assert candidates is not None
    assert int(candidates.wl_evaluated.sum()) == 1
    evaluated_per_anchor = candidates.wl_evaluated.any(dim=0)
    assert int(evaluated_per_anchor.sum()) == 1
    assert torch.all(candidates.wl_similarities[:, ~evaluated_per_anchor] == 1.0)


def test_class_pair_wl_separability_is_fold_local():
    labels = torch.tensor([0, 0, 1, 1, 0, 1])
    kernels = torch.eye(6).repeat(2, 1, 1)
    for order in range(2):
        kernels[order, :2, :2] = 0.9
        kernels[order, 2:4, 2:4] = 0.8
        kernels[order, :2, 2:4] = 0.2
        kernels[order, 2:4, :2] = 0.2
    first = build_class_pair_wl_separability(kernels, labels, [0, 1, 2, 3])
    kernels[:, 4:, :] = 1.0
    kernels[:, :, 4:] = 1.0
    second = build_class_pair_wl_separability(kernels, labels, [0, 1, 2, 3])
    assert torch.allclose(first, second)
    assert torch.all(first[0, 1] > 0.0)
    assert torch.allclose(first[0, 1], first[1, 0])


def test_cross_class_generation_uses_closest_eligible_other_class_graph():
    torch.manual_seed(29)
    graphs = [
        make_graph(0, [0, 0, 0, 0]),
        make_graph(0, [0, 1, 0, 1]),
        make_graph(1, [1, 1, 1, 1]),
        make_graph(1, [2, 2, 2, 2]),
    ]
    batch = Batch.from_data_list(graphs)
    table = build_node_label_sampling_table(graphs, class_bias=1.0)
    embeddings = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [0.99, 0.01], [0.1, 0.9]]
    )
    pair_separability = torch.zeros((2, 2, 2))
    pair_separability[0, 1] = torch.tensor([0.7, 0.3])
    pair_separability[1, 0] = torch.tensor([0.7, 0.3])
    candidates = generate_cross_class_node_addition_candidates(
        batch,
        embeddings,
        sampling_table=table,
        class_pair_wl_separability=pair_separability,
        informative_threshold=0.05,
        edge_ratio=0.5,
        num_candidates=2,
        wl_iterations=2,
        wl2_iterations=1,
        max_wl_candidates_per_anchor=1,
    )
    assert candidates is not None
    assert candidates.anchor_indices.tolist() == [0, 1, 2, 3]
    assert candidates.negative_indices.tolist() == [2, 3, 0, 1]
    assert candidates.wl_evaluated[0].tolist() == [True, True, True, True]
    assert candidates.wl_evaluated[1].tolist() == [False, False, False, False]
    generated = candidates.batch.to_data_list()
    assert [int(graph.y.item()) for graph in generated[:4]] == [1, 1, 0, 0]


def test_cross_class_loss_applies_both_wl_gates_and_backpropagates():
    class MeanModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 3, bias=False)

        def forward(self, batch):
            hidden = self.linear(batch.x)
            graph = global_mean_pool(hidden, batch.batch)
            return graph, torch.nn.functional.normalize(graph, dim=-1), graph

    torch.manual_seed(31)
    graphs = [
        make_graph(0, [0, 0, 0, 0, 0, 0]),
        make_graph(0, [0, 1, 0, 1, 0, 1]),
        make_graph(1, [1, 1, 1, 1, 1, 1]),
        make_graph(1, [1, 2, 1, 2, 1, 2]),
    ]
    batch = Batch.from_data_list(graphs)
    table = build_node_label_sampling_table(graphs, class_bias=0.8)
    pair_separability = torch.zeros((2, 2, 2))
    pair_separability[0, 1] = torch.tensor([0.75, 0.25])
    pair_separability[1, 0] = torch.tensor([0.75, 0.25])
    model = MeanModel()
    _, original_z, _ = model(batch)
    loss, metrics = cross_class_node_addition_hard_negative_loss(
        model,
        batch,
        original_z,
        sampling_table=table,
        class_pair_wl_separability=pair_separability,
        informative_threshold=0.05,
        edge_ratio=0.5,
        num_candidates=2,
        wl_iterations=2,
        max_wl_candidates_per_anchor=1,
        minimum_embedding_similarity=-1.0,
        minimum_target_wl_similarity=0.0,
        minimum_anchor_wl_dissimilarity=0.0,
        minimum_target_wl_advantage=-1.0,
        negative_margin=0.2,
        temperature=0.1,
    )
    loss.backward()
    assert model.linear.weight.grad is not None
    assert metrics["cross_class_node_add_hard_negative_generated_count"] == 8.0
    assert metrics["cross_class_node_add_hard_negative_wl_evaluated_count"] == 4.0
    assert metrics["cross_class_node_add_hard_negative_selected_count"] == 4.0
    assert metrics["cross_class_node_add_hard_negative_target_wl_similarity"] >= 0.0
    assert metrics["cross_class_node_add_hard_negative_anchor_wl_dissimilarity"] >= 0.0

    _, rejected_metrics = cross_class_node_addition_hard_negative_loss(
        model,
        batch,
        original_z,
        sampling_table=table,
        class_pair_wl_separability=pair_separability,
        informative_threshold=0.05,
        edge_ratio=0.5,
        num_candidates=1,
        wl_iterations=2,
        max_wl_candidates_per_anchor=1,
        minimum_embedding_similarity=-1.0,
        minimum_target_wl_similarity=0.0,
        minimum_anchor_wl_dissimilarity=0.0,
        minimum_target_wl_advantage=2.0,
        negative_margin=0.2,
        temperature=0.1,
    )
    assert rejected_metrics["cross_class_node_add_hard_negative_selected_count"] == 0.0


@pytest.mark.parametrize("pair_mode", ["ordered", "unordered"])
def test_hard_negative_loss_is_differentiable_and_reports_selected_counts(pair_mode, monkeypatch):
    import node_addition_hard_negatives as node_add
    seen_modes = []
    original_similarity = node_add.wl2_histogram_similarity

    def checked_similarity(*args, **kwargs):
        seen_modes.append(kwargs.get("pair_mode", "ordered"))
        return original_similarity(*args, **kwargs)

    monkeypatch.setattr(node_add, "wl2_histogram_similarity", checked_similarity)
    class MeanModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 3, bias=False)

        def forward(self, batch):
            hidden = self.linear(batch.x)
            graph = global_mean_pool(hidden, batch.batch)
            return graph, torch.nn.functional.normalize(graph, dim=-1), graph

    torch.manual_seed(5)
    graph0 = make_graph(0, [0, 1, 0, 1, 0, 1])
    graph1 = make_graph(1, [1, 2, 1, 2, 1, 2])
    batch = Batch.from_data_list([graph0, graph1])
    table = build_node_label_sampling_table([graph0, graph1], class_bias=0.8)
    model = MeanModel()
    _, original_z, _ = model(batch)
    loss, metrics = node_addition_hard_negative_loss(
        model,
        batch,
        original_z,
        wl2_pair_mode=pair_mode,
        sampling_table=table,
        class_informativeness=torch.tensor([0.2, 0.0]),
        class_wl_scalers=torch.tensor([[0.75, 0.25], [0.0, 0.0]]),
        informative_threshold=0.05,
        edge_ratio=0.5,
        num_candidates=3,
        wl_iterations=2,
        max_wl_candidates_per_anchor=1,
        minimum_embedding_similarity=-1.0,
        minimum_wl_dissimilarity=0.0,
        negative_margin=0.2,
        temperature=0.1,
    )
    loss.backward()
    assert seen_modes == [pair_mode]
    assert model.linear.weight.grad is not None
    assert metrics["node_add_hard_negative_generated_count"] == 3.0
    assert metrics["node_add_hard_negative_wl_evaluated_count"] == 1.0
    assert metrics["node_add_hard_negative_wl_ignored_count"] == 2.0
    assert metrics["node_add_hard_negative_selected_count"] == 1.0
    assert metrics["node_add_hard_negative_eligible_class_0_count"] == 1.0
    assert abs(
        metrics["node_add_hard_negative_wl_similarity"]
        - (
            metrics["node_add_hard_negative_wl1_weight"]
            * metrics["node_add_hard_negative_wl1_similarity"]
            + metrics["node_add_hard_negative_wl2_weight"]
            * metrics["node_add_hard_negative_wl2_similarity"]
        )
    ) < 1.0e-6


def test_validation_gradient_alignment_is_a_second_stage_gate():
    class MeanModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 3, bias=False)

        def forward(self, batch):
            hidden = self.linear(batch.x)
            graph = global_mean_pool(hidden, batch.batch)
            return graph, torch.nn.functional.normalize(graph, dim=-1), graph

    torch.manual_seed(17)
    graph0 = make_graph(0, [0, 1, 0, 1, 0, 1])
    graph1 = make_graph(1, [1, 2, 1, 2, 1, 2])
    batch = Batch.from_data_list([graph0, graph1])
    table = build_node_label_sampling_table([graph0, graph1], class_bias=0.8)
    model = MeanModel()
    reference = compute_validation_gradient_reference(
        model,
        [batch],
        device=torch.device("cpu"),
        scope="encoder",
    )
    assert reference is not None
    assert reference.examples == 2
    assert reference.norm > 0.0
    assert model.linear.weight.grad is None

    _, original_z, _ = model(batch)
    loss, metrics = node_addition_hard_negative_loss(
        model,
        batch,
        original_z,
        sampling_table=table,
        class_informativeness=torch.tensor([0.2, 0.0]),
        class_wl_scalers=torch.tensor([[0.75, 0.25], [0.0, 0.0]]),
        informative_threshold=0.05,
        edge_ratio=0.5,
        num_candidates=3,
        wl_iterations=2,
        minimum_embedding_similarity=-1.0,
        minimum_wl_dissimilarity=0.0,
        negative_margin=0.2,
        temperature=0.1,
        validation_gradient_reference=reference,
        validation_gradient_threshold=1.01,
    )
    # The first-stage structural gate accepts the anchor, while an impossible
    # cosine threshold rejects it at the validation-gradient stage.
    assert metrics["node_add_hard_negative_pre_alignment_selected_count"] == 1.0
    assert metrics["node_add_hard_negative_selected_count"] == 0.0
    assert metrics["node_add_hard_negative_gradient_rejected_count"] == 1.0
    assert metrics["node_add_hard_negative_validation_alignment_enabled"] == 1.0
    assert float(loss.detach()) == 0.0
