#!/usr/bin/env python3
"""Run a continuous WL-kernel variant on TU graph-classification datasets.

This script intentionally does not replace the existing exact WL code.  It
builds explicit continuous graph features, then uses their dot product as the
kernel, so the resulting kernel matrix is positive semidefinite by construction.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_recent_gnn_datasets import (  # noqa: E402
    build_adj_list,
    kernel_from_features,
    wl1_features,
    wl2_features,
    wl3_features,
)


@dataclass
class KernelSummary:
    dataset: str
    kernel: str
    same_count: int
    diff_count: int
    same_mean: float
    diff_mean: float
    mean_diff: float
    ratio: float
    p_value: float


class RFFMap:
    """Random Fourier feature map for an RBF kernel on standardized inputs."""

    def __init__(self, input_dim: int, output_dim: int, sigma: float, rng: np.random.Generator):
        self.weight = rng.normal(loc=0.0, scale=1.0 / sigma, size=(input_dim, output_dim))
        self.bias = rng.uniform(0.0, 2.0 * np.pi, size=output_dim)
        self.scale = math.sqrt(2.0 / output_dim)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return self.scale * np.cos(values @ self.weight + self.bias)


def safe_filename(name: str) -> str:
    return name.lower().replace("-", "_")


def normalize_kernel(K: np.ndarray) -> np.ndarray:
    diag = np.diag(K)
    denom = np.sqrt(np.outer(diag, diag))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom == 0.0, 0.0, K / denom)


def kernel_from_dense_features(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    features = np.asarray(features, dtype=np.float64)
    K = features @ features.T
    return K, normalize_kernel(K)


def standardize(values: np.ndarray) -> np.ndarray:
    mean = np.mean(values, axis=0, keepdims=True)
    scale = np.std(values, axis=0, keepdims=True)
    scale = np.where(scale < 1.0e-12, 1.0, scale)
    return (values - mean) / scale


def split_rows(values: np.ndarray, lengths: list[int]) -> list[np.ndarray]:
    parts = []
    start = 0
    for length in lengths:
        end = start + length
        parts.append(values[start:end])
        start = end
    return parts


def rff_layer(
    raw_parts: list[np.ndarray],
    *,
    feature_dim: int,
    sigma: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    lengths = [len(part) for part in raw_parts]
    stacked = np.vstack(raw_parts)
    mapped = RFFMap(stacked.shape[1], feature_dim, sigma, rng).transform(standardize(stacked))
    return split_rows(mapped, lengths)


def rff_layer_unstandardized(
    raw_parts: list[np.ndarray],
    *,
    feature_dim: int,
    sigma: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    mapper = RFFMap(raw_parts[0].shape[1], feature_dim, sigma, rng)
    return [mapper.transform(part).astype(np.float32, copy=False) for part in raw_parts]


class DiagonalRFFMap:
    """Low-memory RFF update for tuple tensors with matching last dimension."""

    def __init__(self, components: int, feature_dim: int, sigma: float, rng: np.random.Generator):
        self.weight = rng.normal(
            loc=0.0,
            scale=1.0 / sigma,
            size=(components, feature_dim),
        ).astype(np.float32)
        self.bias = rng.uniform(0.0, 2.0 * np.pi, size=feature_dim).astype(np.float32)
        self.scale = np.float32(math.sqrt(2.0 / feature_dim))

    def transform(self, components: list[np.ndarray]) -> np.ndarray:
        phase = np.zeros_like(components[0], dtype=np.float32)
        for idx, component in enumerate(components):
            phase += component.astype(np.float32, copy=False) * self.weight[idx]
        phase += self.bias
        np.cos(phase, out=phase)
        phase *= self.scale
        return phase


def graph_feature_from_units(unit_features: list[np.ndarray]) -> np.ndarray:
    return np.vstack([features.sum(axis=0) for features in unit_features])


def adjacency_positions(graph: dict[int, list[int]]) -> tuple[list[int], list[list[int]], np.ndarray]:
    nodes = sorted(graph)
    pos = {node: idx for idx, node in enumerate(nodes)}
    neighbors = [[pos[neighbor] for neighbor in graph[node]] for node in nodes]
    adjacency = np.zeros((len(nodes), len(nodes)), dtype=float)
    for node in nodes:
        i = pos[node]
        for neighbor in graph[node]:
            adjacency[i, pos[neighbor]] = 1.0
    return nodes, neighbors, adjacency


def continuous_wl1_graph_features(
    graphs: list[dict[int, list[int]]],
    *,
    h: int,
    feature_dim: int,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    graph_infos = [adjacency_positions(graph) for graph in graphs]
    raw_initial = [np.ones((len(nodes), 1), dtype=float) for nodes, _, _ in graph_infos]
    units = rff_layer(raw_initial, feature_dim=feature_dim, sigma=sigma, rng=rng)

    graph_features = [graph_feature_from_units(units)]
    for _ in range(h):
        raw_parts = []
        for unit_features, (_, neighbors, _) in zip(units, graph_infos):
            aggregate = np.zeros_like(unit_features)
            for node_idx, neighbor_indices in enumerate(neighbors):
                if neighbor_indices:
                    aggregate[node_idx] = unit_features[neighbor_indices].sum(axis=0)
            raw_parts.append(np.hstack([unit_features, aggregate]))
        units = rff_layer(raw_parts, feature_dim=feature_dim, sigma=sigma, rng=rng)
        graph_features.append(graph_feature_from_units(units))

    return np.hstack(graph_features)


def initial_pair_raw(adjacency: np.ndarray) -> np.ndarray:
    n = adjacency.shape[0]
    diagonal = np.eye(n, dtype=float)
    return np.stack([diagonal.reshape(-1), adjacency.reshape(-1)], axis=1)


def pair_multiset_embedding(pair_features: np.ndarray) -> np.ndarray:
    """Continuous replacement multiset embedding for 2-WL.

    Exact 2-WL uses the multiset of color pairs
    (c(u,w), c(w,v)) over replacement nodes w.  Here we keep three continuous
    summaries: left sums, right sums, and a diagonal tensor-product sketch via
    elementwise products.
    """
    n, _, d = pair_features.shape
    left_sum = np.repeat(pair_features.sum(axis=1)[:, None, :], n, axis=1)
    right_sum = np.repeat(pair_features.sum(axis=0)[None, :, :], n, axis=0)

    product_sum = np.zeros((n, n, d), dtype=float)
    for w in range(n):
        product_sum += pair_features[:, w, :][:, None, :] * pair_features[w, :, :][None, :, :]

    return np.concatenate([left_sum, right_sum, product_sum], axis=2)


def continuous_wl2_graph_features(
    graphs: list[dict[int, list[int]]],
    *,
    h: int,
    feature_dim: int,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    graph_infos = [adjacency_positions(graph) for graph in graphs]
    raw_initial = [initial_pair_raw(adjacency) for _, _, adjacency in graph_infos]
    flat_units = rff_layer(raw_initial, feature_dim=feature_dim, sigma=sigma, rng=rng)

    shapes = [adjacency.shape[0] for _, _, adjacency in graph_infos]
    units = [part.reshape(n, n, feature_dim) for part, n in zip(flat_units, shapes)]
    graph_features = [np.vstack([features.reshape(-1, feature_dim).sum(axis=0) for features in units])]

    for _ in range(h):
        raw_parts = []
        for pair_features in units:
            replacement = pair_multiset_embedding(pair_features)
            raw = np.concatenate([pair_features, replacement], axis=2)
            raw_parts.append(raw.reshape(-1, raw.shape[2]))
        flat_units = rff_layer(raw_parts, feature_dim=feature_dim, sigma=sigma, rng=rng)
        units = [part.reshape(n, n, feature_dim) for part, n in zip(flat_units, shapes)]
        graph_features.append(np.vstack([features.reshape(-1, feature_dim).sum(axis=0) for features in units]))

    return np.hstack(graph_features)


def initial_triple_raw(adjacency: np.ndarray) -> np.ndarray:
    n = adjacency.shape[0]
    idx = np.arange(n)
    a = idx[:, None, None]
    b = idx[None, :, None]
    c = idx[None, None, :]
    eq_ab = np.broadcast_to(a == b, (n, n, n))
    eq_ac = np.broadcast_to(a == c, (n, n, n))
    eq_bc = np.broadcast_to(b == c, (n, n, n))
    adj_ab = np.broadcast_to(adjacency[:, :, None], (n, n, n))
    adj_ac = np.broadcast_to(adjacency[:, None, :], (n, n, n))
    adj_bc = np.broadcast_to(adjacency[None, :, :], (n, n, n))
    return np.stack([eq_ab, eq_ac, eq_bc, adj_ab, adj_ac, adj_bc], axis=3).reshape(-1, 6).astype(np.float32)


def triple_replacement_components(triple_features: np.ndarray) -> list[np.ndarray]:
    """Continuous replacement-multiset sketch for 3-WL.

    Exact 3-WL uses the multiset over replacement nodes x of
    (c(x,b,c), c(a,x,c), c(a,b,x)).  To keep the h=3 full-dataset run feasible,
    this uses replacement means plus a diagonal third-order interaction sketch.
    """
    n = triple_features.shape[0]
    inv_n = np.float32(1.0 / n)
    replace_a = np.broadcast_to(triple_features.mean(axis=0, dtype=np.float32)[None, :, :, :], triple_features.shape)
    replace_b = np.broadcast_to(triple_features.mean(axis=1, dtype=np.float32)[:, None, :, :], triple_features.shape)
    replace_c = np.broadcast_to(triple_features.mean(axis=2, dtype=np.float32)[:, :, None, :], triple_features.shape)

    product = np.zeros_like(triple_features, dtype=np.float32)
    for x in range(n):
        product += (
            triple_features[x, :, :, :][None, :, :, :]
            * triple_features[:, x, :, :][:, None, :, :]
            * triple_features[:, :, x, :][:, :, None, :]
        )
    product *= inv_n
    return [triple_features, replace_a, replace_b, replace_c, product]


def continuous_wl3_graph_features(
    graphs: list[dict[int, list[int]]],
    *,
    h: int,
    feature_dim: int,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    graph_infos = [adjacency_positions(graph) for graph in graphs]
    shapes = [adjacency.shape[0] for _, _, adjacency in graph_infos]
    raw_initial = [initial_triple_raw(adjacency) for _, _, adjacency in graph_infos]
    flat_units = rff_layer_unstandardized(raw_initial, feature_dim=feature_dim, sigma=sigma, rng=rng)

    units = [part.reshape(n, n, n, feature_dim) for part, n in zip(flat_units, shapes)]
    graph_features = [np.vstack([features.reshape(-1, feature_dim).sum(axis=0) for features in units])]

    for _ in range(h):
        mapper = DiagonalRFFMap(components=5, feature_dim=feature_dim, sigma=sigma, rng=rng)
        next_units = []
        for triple_features in units:
            components = triple_replacement_components(triple_features)
            next_units.append(mapper.transform(components))
        units = next_units
        graph_features.append(np.vstack([features.reshape(-1, feature_dim).sum(axis=0) for features in units]))

    return np.hstack(graph_features)


def same_diff_summary(K: np.ndarray, labels: np.ndarray, dataset: str, kernel_name: str) -> KernelSummary:
    same = []
    diff = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if labels[i] == labels[j]:
                same.append(K[i, j])
            else:
                diff.append(K[i, j])
    same_values = np.asarray(same, dtype=float)
    diff_values = np.asarray(diff, dtype=float)
    same_mean = float(np.mean(same_values)) if len(same_values) else math.nan
    diff_mean = float(np.mean(diff_values)) if len(diff_values) else math.nan
    p_value = math.nan
    if len(same_values) and len(diff_values):
        _, p_value = stats.ttest_ind(same_values, diff_values, equal_var=False)
        p_value = float(p_value)
    return KernelSummary(
        dataset=dataset,
        kernel=kernel_name,
        same_count=int(len(same_values)),
        diff_count=int(len(diff_values)),
        same_mean=same_mean,
        diff_mean=diff_mean,
        mean_diff=same_mean - diff_mean,
        ratio=same_mean / diff_mean if diff_mean else math.nan,
        p_value=p_value,
    )


def covariance_matrix(K: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    classes = np.unique(labels)
    cov = np.zeros((len(classes), len(classes)), dtype=float)
    for i, class_i in enumerate(classes):
        idx_i = np.where(labels == class_i)[0]
        for j, class_j in enumerate(classes):
            idx_j = np.where(labels == class_j)[0]
            cov[i, j] = float(np.mean(K[np.ix_(idx_i, idx_j)]))
    return classes, cov


def fmt(value: float, digits: int = 4) -> str:
    if value is None or not np.isfinite(value):
        return "NA"
    return f"{value:.{digits}f}"


def fmt_p(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "NA"
    if value == 0.0:
        return "<1e-308"
    return f"{value:.2e}"


def distribution_text(labels: np.ndarray) -> str:
    unique, counts = np.unique(labels, return_counts=True)
    return ", ".join(f"{int(label)}:{int(count)}" for label, count in zip(unique, counts))


def matrix_block(classes: np.ndarray, matrix: np.ndarray) -> str:
    rows = ["     " + " ".join(f"{int(label):>8}" for label in classes)]
    for label, row in zip(classes, matrix):
        rows.append(f"{int(label):>4} " + " ".join(f"{value:>8.3f}" for value in row))
    return "\n".join(rows)


def plot_covariances(dataset_name: str, covariances: dict[str, tuple[np.ndarray, np.ndarray]], out_path: Path) -> None:
    names = list(covariances)
    fig, axes = plt.subplots(1, len(names), figsize=(4.9 * len(names), 4.0))
    if len(names) == 1:
        axes = [axes]

    all_values = np.concatenate([matrix.ravel() for _, matrix in covariances.values()])
    vmin = float(np.min(all_values))
    vmax = float(np.max(all_values))
    if abs(vmax - vmin) < 1.0e-12:
        vmax = vmin + 1.0e-6

    for ax, name in zip(axes, names):
        classes, matrix = covariances[name]
        im = ax.imshow(matrix, cmap="viridis", aspect="auto", vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax).set_label("Mean K")
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Class")
        ax.set_ylabel("Class")
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels([str(int(label)) for label in classes])
        ax.set_yticklabels([str(int(label)) for label in classes])
        threshold = (vmin + vmax) / 2.0
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                color = "black" if matrix[i, j] > threshold else "white"
                ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", color=color, fontsize=9)

    fig.suptitle(f"{dataset_name} - Continuous WL Covariances", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def select_indices(labels: np.ndarray, sizes: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    eligible = np.arange(len(labels), dtype=int)
    if args.max_nodes is not None:
        eligible = eligible[sizes[eligible] <= args.max_nodes]
    if args.max_graphs is None or len(eligible) <= args.max_graphs:
        return np.array(sorted(eligible.tolist()), dtype=int)

    rng = np.random.default_rng(args.seed)
    selected = []
    unique = np.unique(labels[eligible])
    per_class = max(1, args.max_graphs // len(unique))
    for label in unique:
        candidates = eligible[labels[eligible] == label]
        take = min(per_class, len(candidates))
        selected.extend(rng.choice(candidates, size=take, replace=False).tolist())
    if len(selected) < args.max_graphs:
        chosen = set(selected)
        remaining = np.array([idx for idx in eligible if idx not in chosen], dtype=int)
        take = min(args.max_graphs - len(selected), len(remaining))
        if take:
            selected.extend(rng.choice(remaining, size=take, replace=False).tolist())
    return np.array(sorted(selected), dtype=int)


def run_dataset(name: str, args: argparse.Namespace) -> dict:
    from torch_geometric.datasets import TUDataset

    dataset = TUDataset(root=str(args.data_root), name=name)
    labels_all = np.array([int(dataset[i].y.item()) for i in range(len(dataset))], dtype=int)
    sizes = np.array([int(dataset[i].num_nodes) for i in range(len(dataset))], dtype=int)
    indices = select_indices(labels_all, sizes, args)
    if len(indices) < 2 or len(np.unique(labels_all[indices])) < 2:
        raise RuntimeError(f"{name}: not enough graphs/classes after selection")

    labels = labels_all[indices]
    graphs = [build_adj_list(dataset[int(idx)]) for idx in indices]
    rng = np.random.default_rng(args.seed)

    print(f"{name}: selected {len(indices)}/{len(dataset)} graphs; labels {distribution_text(labels)}")
    print(f"{name}: computing continuous 1-WL features")
    features_c1 = continuous_wl1_graph_features(
        graphs,
        h=args.h1,
        feature_dim=args.feature_dim,
        sigma=args.sigma,
        rng=rng,
    )
    Kc1, Kc1n = kernel_from_dense_features(features_c1)

    print(f"{name}: computing continuous 2-WL features")
    features_c2 = continuous_wl2_graph_features(
        graphs,
        h=args.h2,
        feature_dim=args.feature_dim,
        sigma=args.sigma,
        rng=rng,
    )
    Kc2, Kc2n = kernel_from_dense_features(features_c2)
    Kcc = normalize_kernel((Kc1n + Kc2n) / 2.0)

    Kc3 = None
    Kc3n = None
    Kc123 = None
    if not args.skip_3wl:
        print(f"{name}: computing continuous 3-WL features (h={args.h3}, dim={args.feature_dim_3wl})")
        features_c3 = continuous_wl3_graph_features(
            graphs,
            h=args.h3,
            feature_dim=args.feature_dim_3wl,
            sigma=args.sigma,
            rng=rng,
        )
        Kc3, Kc3n = kernel_from_dense_features(features_c3)
        Kc123 = normalize_kernel((Kc1n + Kc2n + Kc3n) / 3.0)

    kernels = {
        "C-1-WL": (Kc1, Kc1n),
        "C-2-WL": (Kc2, Kc2n),
        "C-1-WL+C-2-WL": (Kcc, Kcc),
    }
    if Kc3n is not None:
        kernels["C-3-WL"] = (Kc3, Kc3n)
        kernels["C-1+2+3-WL"] = (Kc123, Kc123)

    if not args.no_exact_baseline:
        print(f"{name}: computing exact WL baseline for comparison")
        K1, K1n = kernel_from_features(wl1_features(graphs, args.h1))
        K2, K2n = kernel_from_features(wl2_features(graphs, args.h2))
        K12 = normalize_kernel((K1n + K2n) / 2.0)
        K3 = None
        K3n = None
        K123 = None
        if not args.skip_exact_3wl:
            print(f"{name}: computing exact 3-WL baseline (h={args.h3})")
            K3, K3n = kernel_from_features(wl3_features(graphs, args.h3))
            K123 = normalize_kernel((K1n + K2n + K3n) / 3.0)
        kernels = {
            "Exact 1-WL": (K1, K1n),
            "C-1-WL": (Kc1, Kc1n),
            "Exact 2-WL": (K2, K2n),
            "C-2-WL": (Kc2, Kc2n),
            "Exact 1+2-WL": (K12, K12),
            "C-1+2-WL": (Kcc, Kcc),
        }
        if K3n is not None:
            kernels["Exact 3-WL"] = (K3, K3n)
            kernels["Exact 1+2+3-WL"] = (K123, K123)
        if Kc3n is not None:
            kernels["C-3-WL"] = (Kc3, Kc3n)
            kernels["C-1+2+3-WL"] = (Kc123, Kc123)

    summaries = [same_diff_summary(Kn, labels, name, kernel_name) for kernel_name, (_, Kn) in kernels.items()]
    covariances = {kernel_name: covariance_matrix(Kn, labels) for kernel_name, (_, Kn) in kernels.items()}

    out_npz = args.results_dir / f"continuous_wl_{args.prefix}_{safe_filename(name)}.npz"
    save_dict = {
        "ids": indices,
        "labels": labels,
        "K_cont_1wl": Kc1,
        "Knorm_cont_1wl": Kc1n,
        "K_cont_2wl": Kc2,
        "Knorm_cont_2wl": Kc2n,
        "Knorm_cont_combined": Kcc,
        "Knorm_cont_combined_12": Kcc,
    }
    if Kc3 is not None and Kc3n is not None and Kc123 is not None:
        save_dict.update(
            {
                "K_cont_3wl": Kc3,
                "Knorm_cont_3wl": Kc3n,
                "Knorm_cont_combined_123": Kc123,
            }
        )
    if not args.no_exact_baseline:
        save_dict.update(
            {
                "K_exact_1wl": kernels["Exact 1-WL"][0],
                "Knorm_exact_1wl": kernels["Exact 1-WL"][1],
                "K_exact_2wl": kernels["Exact 2-WL"][0],
                "Knorm_exact_2wl": kernels["Exact 2-WL"][1],
                "Knorm_exact_combined": kernels["Exact 1+2-WL"][1],
                "Knorm_exact_combined_12": kernels["Exact 1+2-WL"][1],
            }
        )
        if "Exact 3-WL" in kernels:
            save_dict.update(
                {
                    "K_exact_3wl": kernels["Exact 3-WL"][0],
                    "Knorm_exact_3wl": kernels["Exact 3-WL"][1],
                    "Knorm_exact_combined_123": kernels["Exact 1+2+3-WL"][1],
                }
            )
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **save_dict)

    out_png = args.results_dir / f"continuous_wl_cov_{args.prefix}_{safe_filename(name)}.png"
    plot_covariances(name, covariances, out_png)

    metadata = {
        "name": name,
        "total_graphs": len(dataset),
        "selected_graphs": len(indices),
        "label_distribution": distribution_text(labels),
        "max_nodes_selected": int(max(len(graph) for graph in graphs)),
        "avg_nodes_selected": float(np.mean([len(graph) for graph in graphs])),
        "summaries": [asdict(summary) for summary in summaries],
        "covariances": {
            kernel_name: {"classes": classes.tolist(), "matrix": matrix.tolist()}
            for kernel_name, (classes, matrix) in covariances.items()
        },
        "npz": str(out_npz),
        "png": str(out_png),
    }
    return metadata


def write_report(results: list[dict], args: argparse.Namespace) -> Path:
    lines = [
        "# Continuous WL Kernel Experiment",
        "",
        "## Idea",
        "",
        "The existing exact WL kernels compress a unit signature with a dictionary key: two signatures share a color only when the current color and the whole replacement/neighborhood multiset are exactly identical. This experiment keeps the old code intact and adds a continuous variant.",
        "",
        "The continuous version represents each unit by random Fourier features of a numeric signature. For 1-WL the signature is `[self, sum(neighbor units)]`. For 2-WL the signature is `[self pair, left replacement sum, right replacement sum, elementwise-product replacement sketch]`. For 3-WL the unit is an ordered triple, initialized by equality and adjacency bits, then updated from the three replacement means plus a diagonal third-order replacement sketch. Graph features are sums of unit features over all iterations, and the graph kernel is the dot product of those explicit features, normalized to unit diagonal.",
        "",
        "This is a reasonable prototype because near-matching multisets can receive partial similarity instead of collapsing to unrelated color ids. It is also feasible for MUTAG and PTC_MR because the largest selected graph has only tens of nodes. The tradeoff is that this is no longer an exact WL color refinement/isomorphism test; it introduces bandwidth, random-feature dimension, and seed hyperparameters.",
        "",
        "## Configuration",
        "",
        f"- Datasets: {', '.join(args.datasets)}",
        f"- Max graphs: {args.max_graphs if args.max_graphs is not None else 'all'}",
        f"- Max nodes: {args.max_nodes if args.max_nodes is not None else 'none'}",
        f"- 1-WL iterations: h={args.h1}",
        f"- 2-WL iterations: h={args.h2}",
        f"- 3-WL included: {'no' if args.skip_3wl else 'yes'}",
        f"- 3-WL iterations: h={args.h3 if not args.skip_3wl else 'not run'}",
        f"- 1/2-WL random Fourier feature dimension: {args.feature_dim}",
        f"- 3-WL random Fourier feature dimension: {args.feature_dim_3wl if not args.skip_3wl else 'not run'}",
        f"- RBF sigma / diagonal update scale: {args.sigma}",
        f"- Seed: {args.seed}",
        f"- Exact WL baseline included: {'no' if args.no_exact_baseline else 'yes'}",
        f"- Exact 3-WL baseline included: {'no' if args.no_exact_baseline or args.skip_exact_3wl else 'yes'}",
        "",
        "## Summary",
        "",
    ]

    kernel_names = [summary["kernel"] for summary in results[0]["summaries"]] if results else []
    header = "| Dataset | Graphs | Labels | " + " | ".join(f"{name} Diff | {name} p" for name in kernel_names) + " |"
    separator = "|---|---:|---|" + "|".join("---:|---:" for _ in kernel_names) + "|"
    lines.extend([header, separator])
    for result in results:
        by_kernel = {summary["kernel"]: summary for summary in result["summaries"]}
        cells = [result["name"], str(result["selected_graphs"]), result["label_distribution"]]
        for kernel_name in kernel_names:
            summary = by_kernel[kernel_name]
            cells.extend([fmt(summary["mean_diff"]), fmt_p(summary["p_value"])])
        lines.append("| " + " | ".join(cells) + " |")

    lines.append("")
    lines.append("---")
    lines.append("")

    for result in results:
        lines.extend(
            [
                f"## Dataset: {result['name']}",
                "",
                f"- Total graphs in PyG TUDataset: {result['total_graphs']}",
                f"- Graphs used: {result['selected_graphs']}",
                f"- Used label distribution: {result['label_distribution']}",
                f"- Average selected nodes: {result['avg_nodes_selected']:.1f}",
                f"- Max selected nodes: {result['max_nodes_selected']}",
                f"- Saved kernels: `{result['npz']}`",
                f"- Covariance plot: `{result['png']}`",
                "",
                "### Same-vs-Different Label Statistics",
                "",
                "| Kernel | Same Mean | Diff Mean | Mean Diff | Ratio | p-value |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for summary in result["summaries"]:
            lines.append(
                "| "
                + " | ".join(
                    [
                        summary["kernel"],
                        fmt(summary["same_mean"]),
                        fmt(summary["diff_mean"]),
                        fmt(summary["mean_diff"]),
                        fmt(summary["ratio"]),
                        fmt_p(summary["p_value"]),
                    ]
                )
                + " |"
            )
        lines.extend(["", "### Covariance Matrices", ""])
        for kernel_name, info in result["covariances"].items():
            lines.extend(
                [
                    f"#### {kernel_name}",
                    "```text",
                    matrix_block(np.asarray(info["classes"]), np.asarray(info["matrix"])),
                    "```",
                    "",
                ]
            )
        lines.extend(["---", ""])

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    return args.report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=["MUTAG", "PTC_MR"])
    parser.add_argument("--data-root", type=Path, default=Path("data/TUDataset"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--report", type=Path, default=Path("CONTINUOUS_WL_KERNEL_RESULTS.md"))
    parser.add_argument("--prefix", type=str, default="full")
    parser.add_argument("--max-graphs", type=int, default=None)
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--h1", type=int, default=3)
    parser.add_argument("--h2", type=int, default=1)
    parser.add_argument("--h3", type=int, default=3)
    parser.add_argument("--feature-dim", type=int, default=64)
    parser.add_argument("--feature-dim-3wl", type=int, default=16)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--skip-3wl", action="store_true")
    parser.add_argument("--skip-exact-3wl", action="store_true")
    parser.add_argument("--no-exact-baseline", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for dataset_name in args.datasets:
        results.append(run_dataset(dataset_name, args))

    report = write_report(results, args)
    print(f"Saved report to {report}")
    print("Saved metadata:")
    print(json.dumps([{key: value for key, value in item.items() if key not in {'covariances'}} for item in results], indent=2))


if __name__ == "__main__":
    main()
