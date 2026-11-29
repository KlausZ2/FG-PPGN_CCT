from __future__ import annotations

import networkx as nx
import numpy as np
import torch

from molecule_gnn.brec import (
    graph6_to_sample,
    hotelling_t2,
    random_node_groups,
    select_pair_ids,
)
from molecule_gnn.brec_fg_ppgn import (
    BRECRandomGroupFGPPGN,
    build_brec_model,
)
from molecule_gnn.dataset import collate_dense, collate_sparse
from molecule_gnn.models import FGPPGN


def _graph6(graph: nx.Graph) -> bytes:
    return nx.to_graph6_bytes(graph, header=False).strip()


def test_random_groups_are_reproducible_and_have_sizes_three_to_five() -> None:
    first = random_node_groups(num_nodes=17, seed=2023, draw_id=11)
    second = random_node_groups(num_nodes=17, seed=2023, draw_id=11)
    for left, right in zip(first, second):
        np.testing.assert_array_equal(left, right)
    group_types, members, pointers = first
    sizes = np.diff(pointers)
    assert len(group_types) == 5  # ceil(17 / 4)
    assert np.all((3 <= sizes) & (sizes <= 5))
    np.testing.assert_array_equal(group_types, sizes - 3)
    for start, stop in zip(pointers[:-1], pointers[1:]):
        assert np.unique(members[start:stop]).size == stop - start


def test_brec_specific_fg_model_is_separate_and_all_models_accept_brec() -> None:
    assert BRECRandomGroupFGPPGN is not FGPPGN
    encoded = _graph6(nx.cycle_graph(8))
    samples = [
        graph6_to_sample(encoded, sample_id=index, rwse_steps=4, random_group_seed=7)
        for index in range(2)
    ]
    pair_cfg = {
        "pair_dim": 12,
        "message_dim": 8,
        "pair_layers": 1,
        "pair_mlp_depth": 2,
        "group_phi_dim": 8,
        "group_dim": 12,
        "group_type_dim": 4,
        "dropout": 0.0,
        "lambda_init": 0.1,
    }
    gin_cfg = {
        "hidden_dim": 16,
        "layers": 2,
        "rwse_dim": 4,
        "dropout": 0.0,
    }
    configurations = {
        "fg_ppgn": pair_cfg,
        "ppgn": pair_cfg,
        "gin_plus_rwse": gin_cfg,
    }
    for model_name, model_cfg in configurations.items():
        model = build_brec_model(
            model_name,
            model_cfg,
            rwse_steps=4,
            num_tasks=4,
        ).eval()
        collate = collate_sparse if model_name == "gin_plus_rwse" else collate_dense
        with torch.no_grad():
            output = model(collate(samples))
        assert output.shape == (2, 4)
        assert torch.isfinite(output).all()


def test_brec_selection_and_zero_hotelling_statistic() -> None:
    selected = select_pair_ids(1)
    assert selected == [0, 60, 160, 260, 360, 380]
    embeddings = torch.randn(32, 4).repeat_interleave(2, dim=0)
    assert hotelling_t2(embeddings) == 0.0
