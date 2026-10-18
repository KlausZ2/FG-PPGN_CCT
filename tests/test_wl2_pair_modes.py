"""Check pair counts and vertex-permutation invariance for the 2-WL ablation."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import sys

import pytest
import numpy as np
import torch
from torch_geometric.data import Data

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from train_gin_gine_wl_node_labels import initial_wl2_colors, wl2_features
from node_addition_hard_negatives import histogram_cosine, wl2_histogram_similarity


def toy_graph(permutation=(0, 1, 2, 3)):
    labels = [(0,), (1,), (0,), (2,)]
    edges = [(0, 1), (1, 2), (2, 3), (1, 3)]
    adj = {i: [] for i in range(4)}
    reordered = [None] * 4
    for old, new in enumerate(permutation):
        reordered[new] = labels[old]
    for u, v in edges:
        adj[permutation[u]].append(permutation[v])
        adj[permutation[v]].append(permutation[u])
    return {"adj": adj, "labels": tuple(reordered)}


def reference_features(graphs, h, unordered):
    """Small, direct dictionary implementation independent of NumPy encoding."""
    colors = []
    mapping = {}
    for graph in graphs:
        row = {}
        for u in graph["adj"]:
            for v in graph["adj"]:
                if unordered and v < u:
                    continue
                labels = (graph["labels"][u], graph["labels"][v])
                signature = (tuple(sorted(labels)) if unordered else labels, u == v, v in graph["adj"][u])
                row[(u, v)] = mapping.setdefault(signature, len(mapping))
        colors.append(row)
    features = [Counter({(0, c): n for c, n in Counter(row.values()).items()}) for row in colors]
    for t in range(1, h + 1):
        mapping = {}
        updated = []
        for graph, row in zip(graphs, colors):
            next_row = {}
            def lookup(u, v):
                return row[tuple(sorted((u, v))) if unordered else (u, v)]
            for u, v in row:
                messages = []
                for w in graph["adj"]:
                    message = (lookup(u, w), lookup(w, v))
                    messages.append(tuple(sorted(message)) if unordered else message)
                signature = (row[(u, v)], tuple(sorted(Counter(messages).items())))
                next_row[(u, v)] = mapping.setdefault(signature, len(mapping))
            updated.append(next_row)
        colors = updated
        for feature, row in zip(features, colors):
            feature.update({(t, c): n for c, n in Counter(row.values()).items()})
    return [dict(row) for row in features]


@pytest.mark.parametrize("mode,mass", [("ordered", 16), ("unordered", 10)])
def test_reference_permutation_invariance_and_mass(mode, mass):
    graphs = [toy_graph(p) for p in permutations(range(4))]
    # Also exercise different sizes, isolated vertices, and the empty graph.
    graphs += [{"adj": {0: []}, "labels": ((1,),)}, {"adj": {}, "labels": ()}]
    actual = wl2_features(graphs, 3, pair_mode=mode)
    assert actual == reference_features(graphs, 3, unordered=mode == "unordered")
    assert all(row == actual[0] for row in actual[:24])
    for t in range(4):
        assert sum(n for (round_id, _), n in actual[0].items() if round_id == t) == mass
    assert actual[-1] == {}


def test_default_remains_historical_ordered_and_diagonals_are_retained():
    graphs = [toy_graph()]
    assert wl2_features(graphs, 2) == reference_features(graphs, 2, unordered=False)
    colors = initial_wl2_colors(graphs, pair_mode="unordered")[0]
    assert len(colors) == 10
    assert all((i, i) in colors for i in range(4))
    assert all(u <= v for u, v in colors)


def test_reject_unknown_mode():
    with pytest.raises(ValueError, match="pair mode"):
        wl2_features([toy_graph()], 1, pair_mode="typo")


@pytest.mark.parametrize("mode", ["ordered", "unordered"])
@pytest.mark.parametrize("depth", [0, 1, 2, 3])
def test_online_mining_matches_reference_and_context_features(mode, depth):
    rng = np.random.default_rng(42)
    for size in (1, 3, 6, 9):
        graphs, data = [], []
        for n in (size, size + 1):
            adj = {i: [] for i in range(n)}
            for u in range(n):
                for v in range(u + 1, n):
                    if rng.random() < 0.4:
                        adj[u].append(v)
                        adj[v].append(u)
            labels = tuple((int(c),) for c in rng.integers(0, 3, n))
            graph = {"adj": adj, "labels": labels}
            edges = [(u, v) for u in adj for v in adj[u]]
            graphs.append(graph)
            data.append(Data(x=torch.tensor(labels, dtype=torch.float32),
                             edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T,
                             num_nodes=n))
        expected = histogram_cosine(*reference_features(graphs, depth, unordered=mode == "unordered"))
        assert wl2_histogram_similarity(*data, depth, pair_mode=mode) == expected
        assert histogram_cosine(*wl2_features(graphs, depth, pair_mode=mode)) == expected
        if mode == "ordered":
            assert wl2_histogram_similarity(*data, depth) == expected
