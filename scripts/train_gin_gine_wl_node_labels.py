#!/usr/bin/env python3
"""Train GIN/GINE baselines and WL-guided contrastive variants.

This variant keeps the original training code separate and changes only the WL
kernel initialization: initial WL colors use discrete node labels from
``data.x`` when available.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, GINConv, global_add_pool, global_mean_pool

from run_recent_gnn_datasets import (
    analyze_kernel,
    kernel_from_features,
)


DATASETS = [
    "MUTAG",
    "PTC_MR",
    "PROTEINS",
    "NCI1",
    "COLLAB",
    "IMDB-BINARY",
    "IMDB-MULTI",
    "REDDIT-BINARY",
    "REDDIT-MULTI-5K",
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_name(name: str) -> str:
    return name.lower().replace("-", "_")


def label_distribution(labels: np.ndarray) -> str:
    unique, counts = np.unique(labels, return_counts=True)
    return ", ".join(f"{int(label)}:{int(count)}" for label, count in zip(unique, counts))


def compress_one(signature, mapping):
    color = mapping.get(signature)
    if color is None:
        color = len(mapping)
        mapping[signature] = color
    return color


def node_label_signature(row: torch.Tensor) -> tuple:
    values = row.detach().cpu()
    if values.dim() == 0:
        return (int(values.item()),)
    if values.numel() > 0:
        is_binary = bool(torch.all((values == 0) | (values == 1)).item())
        if is_binary and abs(float(values.sum().item()) - 1.0) < 1.0e-6:
            return (int(torch.argmax(values).item()),)
    return tuple(float(value) for value in values.tolist())


def build_labeled_graph(data) -> dict:
    edge_index = data.edge_index.detach().cpu().numpy()
    n = int(data.num_nodes)
    adj = {i: set() for i in range(n)}
    for u, v in edge_index.T:
        u = int(u)
        v = int(v)
        if u != v:
            adj[u].add(v)
            adj[v].add(u)

    if getattr(data, "x", None) is None:
        labels = tuple((0,) for _ in range(n))
    else:
        x = data.x.detach().cpu()
        if x.dim() == 1:
            x = x.view(-1, 1)
        labels = tuple(node_label_signature(x[idx]) for idx in range(n))
    return {"adj": {node: sorted(neighbors) for node, neighbors in adj.items()}, "labels": labels}


def graph_nodes(graph: dict) -> list[int]:
    return sorted(graph["adj"])


def graph_size(graph: dict) -> int:
    return len(graph["adj"])


def initial_node_colors(graphs: list[dict]) -> list[dict[int, int]]:
    mapping = {}
    colors = []
    for graph in graphs:
        labels = graph["labels"]
        colors.append({node: compress_one(labels[node], mapping) for node in graph_nodes(graph)})
    return colors


def wl1_features(graphs: list[dict], h: int) -> list[dict[tuple[int, int], int]]:
    colors = initial_node_colors(graphs)
    features = []
    for graph_colors in colors:
        feature = Counter()
        for color, count in Counter(graph_colors.values()).items():
            feature[(0, color)] += count
        features.append(feature)

    for t in range(1, h + 1):
        mapping = {}
        new_colors = []
        for graph, graph_colors in zip(graphs, colors):
            next_colors = {}
            for v in graph_nodes(graph):
                signature = (graph_colors[v], tuple(sorted(graph_colors[u] for u in graph["adj"][v])))
                next_colors[v] = compress_one(signature, mapping)
            new_colors.append(next_colors)
        colors = new_colors
        for idx, graph_colors in enumerate(colors):
            for color, count in Counter(graph_colors.values()).items():
                features[idx][(t, color)] += count
    return [dict(feature) for feature in features]


def initial_wl2_colors(graphs: list[dict]) -> list[dict[tuple[int, int], int]]:
    mapping = {}
    colors = []
    for graph in graphs:
        graph_colors = {}
        labels = graph["labels"]
        for u in graph_nodes(graph):
            neigh = set(graph["adj"][u])
            for v in graph_nodes(graph):
                signature = (labels[u], labels[v], u == v, v in neigh)
                graph_colors[(u, v)] = compress_one(signature, mapping)
        colors.append(graph_colors)
    return colors


def wl2_features(graphs: list[dict], h: int) -> list[dict[tuple[int, int], int]]:
    colors = initial_wl2_colors(graphs)
    features = []
    for graph_colors in colors:
        feature = Counter()
        for color, count in Counter(graph_colors.values()).items():
            feature[(0, color)] += count
        features.append(feature)

    for t in range(1, h + 1):
        mapping = {}
        new_colors = []
        for graph, graph_colors in zip(graphs, colors):
            nodes = graph_nodes(graph)
            next_colors = {}
            for u in nodes:
                for v in nodes:
                    pair_counts = Counter((graph_colors[(u, w)], graph_colors[(w, v)]) for w in nodes)
                    signature = (graph_colors[(u, v)], tuple(sorted(pair_counts.items())))
                    next_colors[(u, v)] = compress_one(signature, mapping)
            new_colors.append(next_colors)
        colors = new_colors
        for idx, graph_colors in enumerate(colors):
            for color, count in Counter(graph_colors.values()).items():
                features[idx][(t, color)] += count
    return [dict(feature) for feature in features]


def initial_wl3_colors(graphs: list[dict]) -> list[dict[tuple[int, int, int], int]]:
    mapping = {}
    colors = []
    for graph in graphs:
        graph_colors = {}
        nodes = graph_nodes(graph)
        labels = graph["labels"]
        adjacency = {u: set(graph["adj"][u]) for u in nodes}
        for a in nodes:
            for b in nodes:
                for c in nodes:
                    signature = (
                        labels[a],
                        labels[b],
                        labels[c],
                        a == b,
                        a == c,
                        b == c,
                        b in adjacency[a],
                        c in adjacency[a],
                        c in adjacency[b],
                    )
                    graph_colors[(a, b, c)] = compress_one(signature, mapping)
        colors.append(graph_colors)
    return colors


def wl3_features(graphs: list[dict], h: int) -> list[dict[tuple[int, int], int]]:
    colors = initial_wl3_colors(graphs)
    features = []
    for graph_colors in colors:
        feature = Counter()
        for color, count in Counter(graph_colors.values()).items():
            feature[(0, color)] += count
        features.append(feature)

    for t in range(1, h + 1):
        mapping = {}
        new_colors = []
        for graph, graph_colors in zip(graphs, colors):
            nodes = graph_nodes(graph)
            next_colors = {}
            for a in nodes:
                for b in nodes:
                    for c in nodes:
                        replacement_counts = Counter(
                            (
                                graph_colors[(x, b, c)],
                                graph_colors[(a, x, c)],
                                graph_colors[(a, b, x)],
                            )
                            for x in nodes
                        )
                        signature = (graph_colors[(a, b, c)], tuple(sorted(replacement_counts.items())))
                        next_colors[(a, b, c)] = compress_one(signature, mapping)
            new_colors.append(next_colors)
        colors = new_colors
        for idx, graph_colors in enumerate(colors):
            for color, count in Counter(graph_colors.values()).items():
                features[idx][(t, color)] += count
    return [dict(feature) for feature in features]


def format_float(value: float, digits: int = 4) -> str:
    if value is None or not math.isfinite(float(value)):
        return "NA"
    return f"{float(value):.{digits}f}"


def covariance_matrix(K: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique = np.unique(labels)
    cov = np.zeros((len(unique), len(unique)), dtype=float)
    for i, label_i in enumerate(unique):
        idx_i = np.where(labels == label_i)[0]
        for j, label_j in enumerate(unique):
            idx_j = np.where(labels == label_j)[0]
            cov[i, j] = float(np.mean(K[np.ix_(idx_i, idx_j)]))
    return unique, cov


def matrix_block(classes: Iterable[int], matrix: Iterable[Iterable[float]]) -> str:
    class_list = [int(item) for item in classes]
    rows = ["     " + " ".join(f"{label:>8}" for label in class_list)]
    for label, row in zip(class_list, matrix):
        rows.append(f"{label:>4} " + " ".join(f"{float(value):>8.3f}" for value in row))
    return "\n".join(rows)


def plot_wl_covariances(covariances: dict[str, dict], dataset_name: str, out_path: Path) -> None:
    if not covariances:
        return
    names = list(covariances.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(5.6 * len(names), 4.2))
    if len(names) == 1:
        axes = [axes]

    all_values = np.concatenate([
        np.asarray(info["matrix"], dtype=float).ravel()
        for info in covariances.values()
    ])
    vmin = float(np.min(all_values))
    vmax = float(np.max(all_values))
    if abs(vmax - vmin) < 1.0e-12:
        vmax = vmin + 1.0e-6

    for ax, name in zip(axes, names):
        info = covariances[name]
        classes = [int(item) for item in info["classes"]]
        matrix = np.asarray(info["matrix"], dtype=float)
        im = ax.imshow(matrix, cmap="viridis", aspect="auto", vmin=vmin, vmax=vmax)
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Mean K")

        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels([str(label) for label in classes])
        ax.set_yticklabels([str(label) for label in classes])
        ax.set_xlabel("Class")
        ax.set_ylabel("Class")
        ax.set_title(name, fontsize=12, fontweight="bold")

        threshold = (vmin + vmax) / 2.0
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                color = "black" if matrix[i, j] > threshold else "white"
                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]:.3f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=10,
                    fontweight="bold",
                )

    fig.suptitle(f"{dataset_name} - Covariance Matrices", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def estimate_3wl_work(sizes: np.ndarray) -> int:
    return int((sizes.astype(object) ** 4).sum())


def select_indices(
    labels: np.ndarray,
    sizes: np.ndarray,
    *,
    max_graphs: int | None,
    max_nodes: int | None,
    seed: int,
) -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(seed)
    eligible = np.arange(len(labels), dtype=int)
    skipped_by_size = 0
    if max_nodes is not None:
        keep = sizes <= max_nodes
        skipped_by_size = int(np.sum(~keep))
        eligible = eligible[keep]

    if max_graphs is None or len(eligible) <= max_graphs:
        return np.array(sorted(eligible.tolist()), dtype=int), skipped_by_size

    selected: list[int] = []
    unique = np.unique(labels[eligible])
    per_class = max(1, max_graphs // max(1, len(unique)))
    for label in unique:
        candidates = eligible[labels[eligible] == label]
        take = min(per_class, len(candidates))
        if take > 0:
            selected.extend(rng.choice(candidates, size=take, replace=False).tolist())

    if len(selected) < max_graphs:
        chosen = set(selected)
        remaining = np.array([idx for idx in eligible if idx not in chosen], dtype=int)
        if len(remaining) > 0:
            take = min(max_graphs - len(selected), len(remaining))
            selected.extend(rng.choice(remaining, size=take, replace=False).tolist())

    return np.array(sorted(selected), dtype=int), skipped_by_size


def stratified_split(
    labels: np.ndarray,
    *,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple[list[int], list[int], list[int]]:
    rng = np.random.default_rng(seed)
    train: list[int] = []
    val: list[int] = []
    test: list[int] = []
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        rng.shuffle(idx)
        n = len(idx)
        if n >= 3:
            n_test = max(1, int(round(n * (1.0 - train_ratio - val_ratio))))
            n_val = max(1, int(round(n * val_ratio)))
            if n_test + n_val >= n:
                n_test = 1
                n_val = 1
            n_train = n - n_val - n_test
        elif n == 2:
            n_train, n_val, n_test = 1, 0, 1
        else:
            n_train, n_val, n_test = 1, 0, 0
        train.extend(idx[:n_train].tolist())
        val.extend(idx[n_train : n_train + n_val].tolist())
        test.extend(idx[n_train + n_val : n_train + n_val + n_test].tolist())

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    if not val:
        val = test.copy()
    if not test:
        test = val.copy()
    return train, val, test


def stratified_kfold(
    labels: np.ndarray,
    folds: int,
    *,
    seed: int,
    protocol: str,
) -> list[tuple[list[int], list[int], list[int]]]:
    """Return train/val/test indices for stratified outer folds.

    The test fold is fold ``f`` and validation is fold ``f+1``. This keeps all
    graphs in test exactly once when ``folds`` divides each class approximately,
    while avoiding an extra nested CV dependency.
    """
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[np.ndarray]] = {}
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        rng.shuffle(idx)
        by_class[int(label)] = [part.astype(int) for part in np.array_split(idx, folds)]

    fold_splits: list[tuple[list[int], list[int], list[int]]] = []
    for fold in range(folds):
        if protocol == "paper":
            val_fold = fold
        else:
            val_fold = (fold + 1) % folds if folds > 2 else fold
        test_parts = [parts[fold] for parts in by_class.values()]
        val_parts = [parts[val_fold] for parts in by_class.values()]
        train_parts = [
            np.concatenate([part for idx, part in enumerate(parts) if idx not in {fold, val_fold}])
            if folds > 2 and protocol != "paper"
            else np.concatenate([part for idx, part in enumerate(parts) if idx != fold])
            for parts in by_class.values()
        ]
        train = np.concatenate(train_parts).astype(int).tolist()
        val = np.concatenate(val_parts).astype(int).tolist()
        test = np.concatenate(test_parts).astype(int).tolist()
        rng.shuffle(train)
        rng.shuffle(val)
        rng.shuffle(test)
        fold_splits.append((train, val, test))
    return fold_splits


def make_mlp(in_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.BatchNorm1d(out_dim),
        nn.ReLU(),
        nn.Linear(out_dim, out_dim),
    )


def wl3_h0_features(graphs: list[dict]) -> list[dict[tuple[int, int], int]]:
    """Fast initial 3-WL ordered-triple histogram.

    This is the t=0 3-tuple structural coloring: equality pattern plus the
    three pairwise adjacency bits. It avoids materializing all tuple colors.
    """
    global_mapping = {}
    features: list[dict[tuple[int, int], int]] = []
    for graph in graphs:
        nodes = graph_nodes(graph)
        labels = graph["labels"]
        adjacency = {u: set(graph["adj"][u]) for u in nodes}
        counts: dict[tuple[int, int], int] = {}
        for a in nodes:
            adj_a = adjacency[a]
            for b in nodes:
                adj_b = adjacency[b]
                for c in nodes:
                    signature = (
                        labels[a],
                        labels[b],
                        labels[c],
                        a == b,
                        a == c,
                        b == c,
                        b in adj_a,
                        c in adj_a,
                        c in adj_b,
                    )
                    color = global_mapping.get(signature)
                    if color is None:
                        color = len(global_mapping)
                        global_mapping[signature] = color
                    key = (0, color)
                    counts[key] = counts.get(key, 0) + 1
        features.append(counts)
    return features


class GraphClassifier(nn.Module):
    def __init__(
        self,
        *,
        model_type: str,
        in_dim: int,
        edge_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_classes: int,
        dropout: float,
        pooling: str,
        projection_dim: int,
    ) -> None:
        super().__init__()
        self.model_type = model_type
        self.dropout = dropout
        self.pooling = pooling
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for layer_idx in range(num_layers):
            layer_in = in_dim if layer_idx == 0 else hidden_dim
            mlp = make_mlp(layer_in, hidden_dim)
            if model_type == "gin":
                conv = GINConv(mlp)
            elif model_type == "gine":
                conv = GINEConv(mlp, edge_dim=edge_dim)
            else:
                raise ValueError(f"unknown model type: {model_type}")
            self.convs.append(conv)
            self.norms.append(nn.BatchNorm1d(hidden_dim))

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, projection_dim),
        )

    def forward(self, batch):
        x = batch.x
        edge_attr = getattr(batch, "edge_attr", None)
        for conv, norm in zip(self.convs, self.norms):
            if self.model_type == "gine":
                x = conv(x, batch.edge_index, edge_attr)
            else:
                x = conv(x, batch.edge_index)
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        if self.pooling == "mean":
            h = global_mean_pool(x, batch.batch)
        else:
            h = global_add_pool(x, batch.batch)

        logits = self.classifier(h)
        z = F.normalize(self.projector(h), dim=-1)
        return logits, z, h


class WLContrastiveLoss(nn.Module):
    def __init__(
        self,
        *,
        kernels: torch.Tensor,
        class_scalers: torch.Tensor,
        hard_thresholds: torch.Tensor,
        tau: float,
        wl_tau: float,
        hard_logit_boost: float,
        hard_margin: float,
        hard_margin_weight: float,
    ) -> None:
        super().__init__()
        self.register_buffer("kernels", kernels.float())
        self.register_buffer("class_scalers", class_scalers.float())
        self.register_buffer("hard_thresholds", hard_thresholds.float())
        self.tau = tau
        self.wl_tau = wl_tau
        self.hard_logit_boost = hard_logit_boost
        self.hard_margin = hard_margin
        self.hard_margin_weight = hard_margin_weight

    def forward(self, z: torch.Tensor, y: torch.Tensor, matrix_id: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        batch_size = z.size(0)
        zero = z.sum() * 0.0
        if batch_size < 2:
            return zero, {"contrastive": 0.0, "hard_margin": 0.0, "hard_pairs": 0.0}

        ids = matrix_id.view(-1).long()
        y = y.view(-1).long()
        eye = torch.eye(batch_size, dtype=torch.bool, device=z.device)
        valid = ~eye
        same = y[:, None] == y[None, :]
        pos_mask = same & valid
        neg_mask = (~same) & valid

        batch_kernels = self.kernels[:, ids][:, :, ids]
        cosine = z @ z.t()
        base_logits = (cosine / self.tau).masked_fill(~valid, -1.0e9)

        anchor_scalers = self.class_scalers[y]
        anchor_thresholds = self.hard_thresholds[y]
        contrastive_num = zero
        contrastive_den = zero
        hard_num = zero
        hard_den = zero
        hard_pair_count = 0.0

        for order_idx in range(batch_kernels.size(0)):
            scaler = anchor_scalers[:, order_idx].clamp(0.0, 1.0)
            if torch.max(scaler).detach().item() <= 1.0e-12:
                continue

            wl_pair = batch_kernels[order_idx].clamp(0.0, 1.0)
            threshold = anchor_thresholds[:, order_idx].view(-1, 1).clamp(0.0, 1.0)
            denom = torch.clamp(1.0 - threshold, min=1.0e-6)
            hard_strength = torch.zeros_like(wl_pair)
            hard_strength[neg_mask] = F.relu(((wl_pair - threshold) / denom)[neg_mask])
            hard_strength = hard_strength.clamp(max=1.0)

            logits = base_logits + self.hard_logit_boost * hard_strength
            log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
            pos_scores = torch.exp(wl_pair / self.wl_tau) * pos_mask.float()
            pos_norm = pos_scores.sum(dim=1, keepdim=True)
            usable = (pos_norm.squeeze(1) > 1.0e-12) & (scaler > 1.0e-12)
            if usable.any():
                q = pos_scores / (pos_norm + 1.0e-12)
                per_anchor = -(q * log_prob).sum(dim=1)
                contrastive_num = contrastive_num + (scaler[usable] * per_anchor[usable]).sum()
                contrastive_den = contrastive_den + scaler[usable].sum()

            hard_pair_weight = hard_strength * scaler.view(-1, 1)
            hard_pair_mask = neg_mask & (hard_pair_weight > 1.0e-12)
            if hard_pair_mask.any():
                margin_violation = F.relu(cosine - self.hard_margin).pow(2)
                hard_num = hard_num + (hard_pair_weight[hard_pair_mask] * margin_violation[hard_pair_mask]).sum()
                hard_den = hard_den + hard_pair_weight[hard_pair_mask].sum()
                hard_pair_count += float(hard_pair_mask.sum().detach().cpu())

        contrastive = contrastive_num / (contrastive_den + 1.0e-12) if contrastive_den.detach().item() > 0 else zero
        hard_margin = hard_num / (hard_den + 1.0e-12) if hard_den.detach().item() > 0 else zero

        total = contrastive + self.hard_margin_weight * hard_margin
        metrics = {
            "contrastive": float(contrastive.detach().cpu()),
            "hard_margin": float(hard_margin.detach().cpu()),
            "hard_pairs": hard_pair_count,
        }
        return total, metrics


def preprocess_data_list(
    dataset: TUDataset,
    selected: np.ndarray,
    *,
    dataset_name: str,
    model_type: str,
    degree_cap: int,
    feature_policy: str,
) -> tuple[list, int, int]:
    data_list = []
    if feature_policy == "auto":
        feature_policy = "gin-paper"
    reddit_names = {"REDDIT-BINARY", "REDDIT-MULTI-5K", "REDDIT-MULTI-12K"}
    degree_feature_names = {"IMDB-BINARY", "IMDB-MULTI", "COLLAB"}
    for local_id, global_id in enumerate(selected):
        data = dataset[int(global_id)].clone()
        if feature_policy == "gin-paper" and dataset_name in reddit_names:
            data.x = torch.ones((int(data.num_nodes), 1), dtype=torch.float)
        elif data.x is None:
            degree = torch.bincount(data.edge_index[0], minlength=int(data.num_nodes)).long()
            degree = torch.clamp(degree, max=degree_cap)
            data.x = F.one_hot(degree, num_classes=degree_cap + 1).float()
        elif feature_policy == "degree" or (
            feature_policy == "gin-paper" and dataset_name in degree_feature_names and dataset.num_features == 0
        ):
            degree = torch.bincount(data.edge_index[0], minlength=int(data.num_nodes)).long()
            degree = torch.clamp(degree, max=degree_cap)
            data.x = F.one_hot(degree, num_classes=degree_cap + 1).float()
        elif feature_policy == "constant":
            data.x = torch.ones((int(data.num_nodes), 1), dtype=torch.float)
        else:
            data.x = data.x.float()

        if model_type == "gine":
            if getattr(data, "edge_attr", None) is None:
                data.edge_attr = torch.ones((data.edge_index.size(1), 1), dtype=torch.float)
            else:
                edge_attr = data.edge_attr
                if edge_attr.dim() == 1:
                    edge_attr = edge_attr.view(-1, 1)
                data.edge_attr = edge_attr.float()

        data.y = data.y.view(-1).long()
        data.matrix_id = torch.tensor([local_id], dtype=torch.long)
        data.graph_id = torch.tensor([int(global_id)], dtype=torch.long)
        data_list.append(data)

    in_dim = int(data_list[0].x.size(-1))
    if model_type == "gine":
        edge_dim = int(data_list[0].edge_attr.size(-1))
    else:
        edge_dim = 0
    return data_list, in_dim, edge_dim


def compute_class_scalers(
    kernels: list[np.ndarray],
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    num_orders = len(kernels)
    num_classes = int(labels.max()) + 1
    scores = np.zeros((num_classes, num_orders), dtype=np.float64)

    for order_idx, kernel in enumerate(kernels):
        classes, cov = covariance_matrix(kernel, labels)
        class_to_pos = {int(label): pos for pos, label in enumerate(classes)}
        for label in range(num_classes):
            pos = class_to_pos.get(label)
            if pos is None or len(classes) <= 1:
                continue
            self_cov = float(cov[pos, pos])
            off_cov = np.delete(cov[pos], pos)
            hardest_off = float(np.max(off_cov))
            margin = self_cov - hardest_off
            remaining_gap = max(1.0e-12, 1.0 - hardest_off)
            scores[label, order_idx] = float(np.clip(margin / remaining_gap, 0.0, 1.0))

    return scores, scores.copy()


def compute_hard_threshold(
    kernels: list[np.ndarray],
    labels: np.ndarray,
    class_scalers: np.ndarray,
    *,
    quantile: float,
) -> np.ndarray:
    num_classes, num_orders = class_scalers.shape
    thresholds = np.ones((num_classes, num_orders), dtype=np.float64)
    for label in range(num_classes):
        anchors = np.where(labels == label)[0]
        if len(anchors) == 0:
            continue
        diff = labels != label
        for order_idx, kernel in enumerate(kernels):
            values = kernel[np.ix_(anchors, diff)].reshape(-1)
            if len(values):
                thresholds[label, order_idx] = float(np.quantile(values, quantile))
    return thresholds


def compute_wl_bundle(
    dataset: TUDataset,
    selected: np.ndarray,
    labels: np.ndarray,
    *,
    orders: list[int],
    h1: int,
    h2: int,
    h3: int,
    max_3wl_nodes: int,
    max_3wl_work: int,
    score_floor: float,
    hard_quantile: float,
    out_prefix: Path,
) -> dict:
    graphs = [build_labeled_graph(dataset[int(i)]) for i in selected]
    max_nodes = max(graph_size(graph) for graph in graphs) if graphs else 0
    if 3 in orders and h3 > 0 and max_nodes > max_3wl_nodes:
        raise RuntimeError(
            f"3-WL requested but selected max_nodes={max_nodes} exceeds --max-3wl-nodes={max_3wl_nodes}"
        )
    if 3 in orders and h3 > 0 and max_3wl_work > 0:
        sizes = np.asarray([graph_size(graph) for graph in graphs], dtype=object)
        work = int((sizes ** 4).sum())
        if work > max_3wl_work:
            raise RuntimeError(
                f"3-WL h={h3} estimated sum(n^4)={work} exceeds --max-3wl-work={max_3wl_work}"
            )

    kernels: list[np.ndarray] = []
    raw_kernels: list[np.ndarray] = []
    analyses: dict[str, dict] = {}
    covariances: dict[str, dict] = {}
    for order in orders:
        if order == 1:
            features = wl1_features(graphs, h1)
        elif order == 2:
            features = wl2_features(graphs, h2)
        elif order == 3:
            features = wl3_h0_features(graphs) if h3 == 0 else wl3_features(graphs, h3)
        else:
            raise ValueError(f"unsupported WL order: {order}")
        raw_kernel, norm_kernel = kernel_from_features(features)
        raw_kernels.append(raw_kernel)
        kernels.append(norm_kernel)
        kernel_name = f"{order}-WL" if order != 3 or h3 != 0 else "3-WL(h=0)"
        analyses[kernel_name] = analyze_kernel(norm_kernel, labels, kernel_name)
        classes, cov = covariance_matrix(norm_kernel, labels)
        covariances[kernel_name] = {
            "classes": classes.astype(int).tolist(),
            "matrix": cov.tolist(),
        }

    informative_scores, class_scalers = compute_class_scalers(kernels, labels)
    hard_thresholds = compute_hard_threshold(kernels, labels, class_scalers, quantile=hard_quantile)

    npz_path = out_prefix.with_suffix(".npz")
    save_dict = {
        "ids": selected,
        "labels": labels,
        "orders": np.asarray(orders, dtype=int),
        "informative_scores": informative_scores,
        "class_scalers": class_scalers,
        "class_weights": class_scalers,
        "hard_thresholds": hard_thresholds,
    }
    for order, raw_kernel, norm_kernel in zip(orders, raw_kernels, kernels):
        save_dict[f"K_{order}wl"] = raw_kernel
        save_dict[f"Knorm_{order}wl"] = norm_kernel
    np.savez_compressed(npz_path, **save_dict)

    metadata_path = out_prefix.with_suffix(".json")
    metadata = {
        "orders": orders,
        "h": {"1": h1, "2": h2, "3": h3},
        "wl_initial_colors": "discrete node labels from data.x; one-hot rows use argmax labels",
        "max_nodes": int(max_nodes),
        "estimated_3wl_work_sum_n4": estimate_3wl_work(
            np.asarray([graph_size(graph) for graph in graphs], dtype=np.int64)
        ),
        "score_floor": score_floor,
        "hard_quantile": hard_quantile,
        "hard_thresholds": hard_thresholds.tolist(),
        "label_distribution": label_distribution(labels),
        "analyses": analyses,
        "covariances": covariances,
        "informativeness_metric": "scaler[c,k] = clip((C_k[c,c] - max_{d!=c} C_k[c,d]) / (1 - max_{d!=c} C_k[c,d]), 0, 1)",
        "npz": str(npz_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    png_path = out_prefix.with_name(f"wl_cov_{out_prefix.name.removeprefix('wl_')}").with_suffix(".png")
    plot_wl_covariances(covariances, out_prefix.name.removeprefix("wl_").upper(), png_path)
    metadata["covariance_png"] = str(png_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "kernels": kernels,
        "orders": orders,
        "informative_scores": informative_scores,
        "class_scalers": class_scalers,
        "class_weights": class_scalers,
        "hard_thresholds": hard_thresholds,
        "npz": npz_path,
        "metadata": metadata_path,
        "covariance_png": png_path,
        "analyses": analyses,
        "covariances": covariances,
    }


@dataclass
class TrainRecord:
    dataset: str
    model: str
    variant: str
    total_graphs: int
    selected_graphs: int
    class_distribution: str
    max_nodes_selected: int
    edge_features: int
    node_features: int
    splits: int
    epochs: int
    batch_size: int
    test_acc_mean: float
    test_acc_std: float
    val_acc_mean: float
    val_acc_std: float
    per_class_test_acc_mean: str
    per_class_test_acc_std: str
    train_seconds: float
    wl_npz: str


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float, dict[int, float]]:
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    class_correct: dict[int, int] = {}
    class_total: dict[int, int] = {}
    for batch in loader:
        batch = batch.to(device)
        logits, _, _ = model(batch)
        y = batch.y.view(-1).long()
        loss = F.cross_entropy(logits, y, reduction="sum")
        total_loss += float(loss.detach().cpu())
        pred = logits.argmax(dim=-1)
        correct += int((pred == y).sum().detach().cpu())
        total += int(y.numel())
        for label in torch.unique(y).detach().cpu().tolist():
            label = int(label)
            mask = y == label
            class_total[label] = class_total.get(label, 0) + int(mask.sum().detach().cpu())
            class_correct[label] = class_correct.get(label, 0) + int((pred[mask] == y[mask]).sum().detach().cpu())
    if total == 0:
        return 0.0, 0.0, {}
    per_class = {
        label: class_correct.get(label, 0) / count
        for label, count in class_total.items()
        if count > 0
    }
    return correct / total, total_loss / total, per_class


def train_variant(
    *,
    dataset_name: str,
    data_list: list,
    labels: np.ndarray,
    model_type: str,
    in_dim: int,
    edge_dim: int,
    num_classes: int,
    wl_bundle: dict | None,
    use_contrastive: bool,
    args,
    out_dir: Path,
    device: torch.device,
) -> TrainRecord:
    split_tests: list[float] = []
    split_vals: list[float] = []
    split_class_tests: dict[int, list[float]] = {int(label): [] for label in np.unique(labels)}
    start = time.time()

    if use_contrastive:
        kernels_tensor = torch.tensor(np.stack(wl_bundle["kernels"], axis=0), dtype=torch.float, device=device)
        class_scalers_tensor = torch.tensor(wl_bundle["class_scalers"], dtype=torch.float, device=device)
        hard_thresholds_tensor = torch.tensor(wl_bundle["hard_thresholds"], dtype=torch.float, device=device)
        contrastive_loss = WLContrastiveLoss(
            kernels=kernels_tensor,
            class_scalers=class_scalers_tensor,
            hard_thresholds=hard_thresholds_tensor,
            tau=args.contrastive_tau,
            wl_tau=args.wl_tau,
            hard_logit_boost=args.hard_logit_boost,
            hard_margin=args.hard_margin,
            hard_margin_weight=args.hard_margin_weight,
        ).to(device)
    else:
        contrastive_loss = None

    if args.cv_folds > 1:
        splits = stratified_kfold(labels, args.cv_folds, seed=args.seed, protocol=args.cv_protocol)
    else:
        splits = [
            stratified_split(
                labels,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                seed=args.seed + split,
            )
            for split in range(args.splits)
        ]

    for split, (train_idx, val_idx, test_idx) in enumerate(splits):
        seed_everything(args.seed + split)
        train_loader = DataLoader([data_list[i] for i in train_idx], batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader([data_list[i] for i in val_idx], batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader([data_list[i] for i in test_idx], batch_size=args.batch_size, shuffle=False)

        social_datasets = {"COLLAB", "IMDB-BINARY", "IMDB-MULTI", "REDDIT-BINARY", "REDDIT-MULTI-5K"}
        pooling = args.pooling
        if pooling == "auto":
            pooling = "mean" if dataset_name in social_datasets else "add"

        model = GraphClassifier(
            model_type=model_type,
            in_dim=in_dim,
            edge_dim=max(1, edge_dim),
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_classes=num_classes,
            dropout=args.dropout,
            pooling=pooling,
            projection_dim=args.projection_dim,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.lr_decay_step,
            gamma=args.lr_decay_gamma,
        )

        best_val = -1.0
        best_test = 0.0
        for epoch in range(1, args.epochs + 1):
            model.train()
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                logits, z, _ = model(batch)
                y = batch.y.view(-1).long()
                loss = F.cross_entropy(logits, y)
                if use_contrastive and contrastive_loss is not None:
                    wl_loss, _ = contrastive_loss(z, y, batch.matrix_id)
                    loss = loss + args.contrastive_weight * wl_loss
                loss.backward()
                optimizer.step()

            val_acc, _, _ = evaluate(model, val_loader, device)
            test_acc, _, test_per_class = evaluate(model, test_loader, device)
            if val_acc >= best_val:
                best_val = val_acc
                best_test = test_acc
                best_test_per_class = test_per_class
                if args.save_models:
                    model_path = out_dir / f"{safe_name(dataset_name)}_{model_type}_{'wlcl' if use_contrastive else 'baseline'}_split{split}.pt"
                    torch.save(model.state_dict(), model_path)
            scheduler.step()

        split_vals.append(best_val)
        split_tests.append(best_test)
        for label in split_class_tests:
            split_class_tests[label].append(float(best_test_per_class.get(label, math.nan)))
        print(
            f"{dataset_name}/{model_type}/{'wlcl' if use_contrastive else 'baseline'} "
            f"fold {split + 1}/{len(splits)}: best_val={best_val:.4f}, test_at_best_val={best_test:.4f}",
            flush=True,
        )

    elapsed = time.time() - start
    variant = "wlcl" if use_contrastive else "baseline"
    per_class_mean = {
        str(label): float(np.nanmean(values))
        for label, values in split_class_tests.items()
    }
    per_class_std = {
        str(label): float(np.nanstd(values))
        for label, values in split_class_tests.items()
    }
    return TrainRecord(
        dataset=dataset_name,
        model=model_type,
        variant=variant,
        total_graphs=0,
        selected_graphs=len(data_list),
        class_distribution=label_distribution(labels),
        max_nodes_selected=max(int(data.num_nodes) for data in data_list),
        edge_features=edge_dim,
        node_features=in_dim,
        splits=len(splits),
        epochs=args.epochs,
        batch_size=args.batch_size,
        test_acc_mean=float(np.mean(split_tests)),
        test_acc_std=float(np.std(split_tests)),
        val_acc_mean=float(np.mean(split_vals)),
        val_acc_std=float(np.std(split_vals)),
        per_class_test_acc_mean=json.dumps(per_class_mean, sort_keys=True),
        per_class_test_acc_std=json.dumps(per_class_std, sort_keys=True),
        train_seconds=elapsed,
        wl_npz=str(wl_bundle["npz"]) if wl_bundle else "",
    )


def resolve_models(requested: str, dataset: TUDataset) -> list[str]:
    if requested == "auto":
        return ["gine"] if dataset.num_edge_features > 0 else ["gin"]
    if requested == "both":
        return ["gin", "gine"]
    return [requested]


def write_summary_csv(records: list[TrainRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(records[0]).keys()))
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def write_report(records: list[TrainRecord], process_log: list[str], args, out_dir: Path, failures: list[dict]) -> Path:
    report_path = out_dir / "GIN_GINE_WL_REPORT.md"
    lines: list[str] = [
        "# GIN/GINE + WL-Guided Contrastive Learning Report",
        "",
        "## Programming / Run Record",
        "",
    ]
    for item in process_log:
        lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "## Assumed Formulas",
            "",
            "The shared encoder follows the requested Figure 3 structure: `G -> encoder -> h_G`, then `h_G -> classifier -> y_hat` and `h_G -> projection head -> z_G`.",
            "",
            "For class `c` and WL order `k`, informativeness is computed from the WL-label covariance matrix:",
            "",
            "```text",
            "C_k[a,b] = mean K_k(i,j | y_i=a, y_j=b)",
            "b* = argmax_{b != c} C_k[c,b]",
            "scaler_{c,k} = clip((C_k[c,c] - C_k[c,b*]) / (1 - C_k[c,b*]), 0, 1)",
            "```",
            "",
            "Each WL order keeps its own unnormalized scaler. If all scalers for a class are zero, examples of that class do not contribute to WLCL and are trained only by cross-entropy.",
            "",
            "```text",
            "L_WLCL = sum_{i,k} scaler_{y_i,k} L_{i,k} / sum_{i,k} scaler_{y_i,k}",
            "```",
            "",
            "For anchor `i` and order `k`, the same-label positive distribution is:",
            "",
            "```text",
            "q_{i,j,k} = exp(K_k(i,j) / tau_wl) / sum_{p: y_p=y_i, p!=i} exp(K_k(i,p) / tau_wl)",
            "L_{i,k} = - sum_j q_{i,j,k} log softmax((z_i dot z_j) / tau)_j",
            "```",
            "",
            "Hard negatives are per-class/per-k different-label pairs whose `K_k(i,j)` is above the configured class/order quantile. Their logits receive an extra denominator boost, and an additional margin term pushes cosine similarity below `m`:",
            "",
            "```text",
            "r_{i,j,k} = clip((K_k(i,j) - q_hard[y_i,k]) / (1 - q_hard[y_i,k]), 0, 1)",
            "logit_{i,j} += beta_hard r_{i,j}  for y_i != y_j",
            "L_hard = mean_{hard i,j} r_{i,j} max(0, cos(z_i,z_j) - m)^2",
            "L_total = CE(y_hat, y) + lambda_contrastive * (L_wl-pos + lambda_hard * L_hard)",
            "```",
            "",
            "During inference only the classifier head is used.",
            "",
            "## Configuration",
            "",
            f"- Datasets: {', '.join(args.datasets)}",
            f"- Mode: {args.mode}",
            f"- Models: {args.models}",
            f"- Epochs: {args.epochs}",
            f"- Splits: {args.splits}",
            f"- CV folds: {args.cv_folds}",
            f"- CV protocol: {args.cv_protocol}",
            f"- Batch size: {args.batch_size}",
            f"- Hidden dim / layers: {args.hidden_dim} / {args.num_layers}",
            f"- Feature policy: {args.feature_policy}",
            f"- Pooling: {args.pooling}",
            f"- WL orders: {', '.join(str(x) for x in args.wl_orders)}",
            f"- WL h1/h2/h3: {args.h1}/{args.h2}/{args.h3}",
            f"- Max graphs: {args.max_graphs}",
            f"- Max nodes: {args.max_nodes}",
            f"- Max 3-WL nodes: {args.max_3wl_nodes}",
            f"- Contrastive weight: {args.contrastive_weight}",
            f"- Hard negative quantile: {args.hard_quantile}",
            "",
            "## Performance",
            "",
            "| Dataset | Model | Variant | Graphs | Labels | Test Acc | Val Acc | Seconds | WL Cache |",
            "|---|---|---|---:|---|---:|---:|---:|---|",
        ]
    )

    for record in records:
        lines.append(
            "| "
            + " | ".join(
                [
                    record.dataset,
                    record.model,
                    record.variant,
                    str(record.selected_graphs),
                    record.class_distribution,
                    f"{format_float(record.test_acc_mean)} +/- {format_float(record.test_acc_std)}",
                    f"{format_float(record.val_acc_mean)} +/- {format_float(record.val_acc_std)}",
                    format_float(record.train_seconds, 1),
                    f"`{record.wl_npz}`" if record.wl_npz else "",
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Per-Class Test Accuracy",
            "",
            "| Dataset | Model | Variant | Class | Test Acc |",
            "|---|---|---|---:|---:|",
        ]
    )
    for record in records:
        means = json.loads(record.per_class_test_acc_mean)
        stds = json.loads(record.per_class_test_acc_std)
        for label in sorted(means, key=lambda item: int(item)):
            lines.append(
                f"| {record.dataset} | {record.model} | {record.variant} | {label} | "
                f"{format_float(means[label])} +/- {format_float(stds.get(label, math.nan))} |"
            )

    baselines = {
        (record.dataset, record.model): record
        for record in records
        if record.variant == "baseline"
    }
    delta_rows: list[str] = []
    for record in records:
        if record.variant == "baseline":
            continue
        baseline = baselines.get((record.dataset, record.model))
        if baseline is None:
            continue
        base_means = json.loads(baseline.per_class_test_acc_mean)
        means = json.loads(record.per_class_test_acc_mean)
        for label in sorted(means, key=lambda item: int(item)):
            if label in base_means:
                delta = float(means[label]) - float(base_means[label])
                delta_rows.append(
                    f"| {record.dataset} | {record.model} | {record.variant} | {label} | "
                    f"{format_float(base_means[label])} | {format_float(means[label])} | {format_float(delta)} |"
                )
    if delta_rows:
        lines.extend(
            [
                "",
                "## Per-Class Delta Vs Baseline",
                "",
                "| Dataset | Model | Variant | Class | Baseline | Variant | Delta |",
                "|---|---|---|---:|---:|---:|---:|",
                *delta_rows,
            ]
        )

    wl_metadata_paths = sorted(out_dir.glob("wl_*.json"))
    if wl_metadata_paths:
        lines.extend(["", "## WL Kernel Label Covariance Matrices", ""])
        for metadata_path in wl_metadata_paths:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            lines.extend(
                [
                    f"### {metadata_path.stem.replace('wl_', '').upper()}",
                    "",
                    f"- Label distribution: {metadata.get('label_distribution', 'NA')}",
                    f"- Covariance plot: `{metadata.get('covariance_png', 'NA')}`",
                    f"- Hard-negative thresholds: `{metadata.get('hard_thresholds', 'NA')}`",
                    f"- Informativeness metric: `{metadata.get('informativeness_metric', 'NA')}`",
                    "",
                ]
            )
            for kernel_name, cov_info in metadata.get("covariances", {}).items():
                lines.extend(
                    [
                        f"#### {kernel_name}",
                        "```text",
                        matrix_block(cov_info["classes"], cov_info["matrix"]),
                        "```",
                        "",
                    ]
                )
            scaler_rows = []
            orders = metadata.get("orders", [])
            npz_path = metadata.get("npz")
            if npz_path and Path(npz_path).exists():
                npz_data = np.load(npz_path)
                if "class_scalers" in npz_data:
                    scalers = npz_data["class_scalers"]
                    for class_idx in range(scalers.shape[0]):
                        cells = [str(class_idx)] + [format_float(scalers[class_idx, order_idx]) for order_idx in range(scalers.shape[1])]
                        scaler_rows.append(cells)
            if scaler_rows:
                lines.extend(["#### Class/K-WL Scalers", ""])
                header = "| Class | " + " | ".join(f"{order}-WL" for order in orders) + " |"
                sep = "|---:|" + "".join("---:|" for _ in orders)
                lines.extend([header, sep])
                for row in scaler_rows:
                    lines.append("| " + " | ".join(row) + " |")
                lines.append("")

    if failures:
        lines.extend(["", "## Failures / Skips", ""])
        for failure in failures:
            lines.append(f"- {failure['dataset']}: {failure['message']}")

    lines.extend(
        [
            "",
            "## Output Files",
            "",
            f"- Summary CSV: `{(out_dir / 'summary.csv').as_posix()}`",
            f"- Summary JSON: `{(out_dir / 'summary.json').as_posix()}`",
            f"- This report: `{report_path.as_posix()}`",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--data-root", type=Path, default=Path("data/TUDataset"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/gin_gine_wl"))
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--mode", choices=["baseline", "wlcl", "both"], default="both")
    parser.add_argument("--models", choices=["auto", "gin", "gine", "both"], default="auto")
    parser.add_argument("--max-graphs", type=int, default=None)
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--degree-cap", type=int, default=100)
    parser.add_argument("--feature-policy", choices=["auto", "gin-paper", "degree", "constant", "provided"], default="gin-paper")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--splits", type=int, default=1)
    parser.add_argument("--cv-folds", type=int, default=0)
    parser.add_argument("--cv-protocol", choices=["nested", "paper"], default="nested")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--pooling", choices=["auto", "add", "mean"], default="auto")
    parser.add_argument("--projection-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr-decay-step", type=int, default=50)
    parser.add_argument("--lr-decay-gamma", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--wl-orders", nargs="*", type=int, default=[1, 2, 3])
    parser.add_argument("--h1", type=int, default=3)
    parser.add_argument("--h2", type=int, default=1)
    parser.add_argument("--h3", type=int, default=1)
    parser.add_argument("--max-3wl-nodes", type=int, default=18)
    parser.add_argument("--max-3wl-work", type=int, default=0)
    parser.add_argument("--wl-score-floor", type=float, default=0.02)
    parser.add_argument("--contrastive-weight", type=float, default=0.1)
    parser.add_argument("--contrastive-tau", type=float, default=0.2)
    parser.add_argument("--wl-tau", type=float, default=0.2)
    parser.add_argument("--hard-quantile", type=float, default=0.9)
    parser.add_argument("--hard-logit-boost", type=float, default=1.0)
    parser.add_argument("--hard-margin", type=float, default=0.0)
    parser.add_argument("--hard-margin-weight", type=float, default=1.0)
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument("--no-cuda", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_name = args.run_name or time.strftime("%Y%m%d_%H%M%S")
    out_dir = args.results_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    process_log = [
        f"Using device: {device}",
        "Using PyG GINConv/GINEConv as the local GIN/GINE implementation.",
        "Baseline variant optimizes only cross-entropy.",
        "WLCL variant adds the Figure-3 projection head and WL-guided contrastive loss.",
    ]
    if device.type == "cpu":
        process_log.append("Torch reports a CPU device in this environment; reduce epochs/batch size for quick checks.")

    records: list[TrainRecord] = []
    failures: list[dict] = []
    wants_wl = args.mode in {"wlcl", "both"}

    for dataset_name in args.datasets:
        try:
            dataset = TUDataset(root=str(args.data_root), name=dataset_name)
            labels_all = np.array([int(dataset[i].y.item()) for i in range(len(dataset))], dtype=int)
            sizes = np.array([int(dataset[i].num_nodes) for i in range(len(dataset))], dtype=int)
            effective_max_nodes = args.max_nodes

            selected, skipped_by_size = select_indices(
                labels_all,
                sizes,
                max_graphs=args.max_graphs,
                max_nodes=effective_max_nodes,
                seed=args.seed,
            )
            if len(selected) < 4 or len(np.unique(labels_all[selected])) < 2:
                raise RuntimeError(
                    f"not enough selected graphs/classes after max_nodes={effective_max_nodes}; selected={len(selected)}"
                )

            labels = labels_all[selected]
            process_log.append(
                f"{dataset_name}: selected {len(selected)}/{len(dataset)} graphs; labels {label_distribution(labels)}; skipped_by_size={skipped_by_size}."
            )

            wl_bundle = None
            if wants_wl:
                wl_prefix = out_dir / f"wl_{safe_name(dataset_name)}"
                wl_bundle = compute_wl_bundle(
                    dataset,
                    selected,
                    labels,
                    orders=args.wl_orders,
                    h1=args.h1,
                    h2=args.h2,
                    h3=args.h3,
                    max_3wl_nodes=args.max_3wl_nodes,
                    max_3wl_work=args.max_3wl_work,
                    score_floor=args.wl_score_floor,
                    hard_quantile=args.hard_quantile,
                    out_prefix=wl_prefix,
                )
                process_log.append(
                    f"{dataset_name}: saved WL cache to {wl_bundle['npz']}."
                )

            for model_type in resolve_models(args.models, dataset):
                data_list, in_dim, edge_dim = preprocess_data_list(
                    dataset,
                    selected,
                    dataset_name=dataset_name,
                    model_type=model_type,
                    degree_cap=args.degree_cap,
                    feature_policy=args.feature_policy,
                )
                variants: Iterable[bool]
                if args.mode == "baseline":
                    variants = [False]
                elif args.mode == "wlcl":
                    variants = [True]
                else:
                    variants = [False, True]

                for use_contrastive in variants:
                    record = train_variant(
                        dataset_name=dataset_name,
                        data_list=data_list,
                        labels=labels,
                        model_type=model_type,
                        in_dim=in_dim,
                        edge_dim=edge_dim,
                        num_classes=int(dataset.num_classes),
                        wl_bundle=wl_bundle,
                        use_contrastive=use_contrastive,
                        args=args,
                        out_dir=out_dir,
                        device=device,
                    )
                    record.total_graphs = len(dataset)
                    records.append(record)
                    process_log.append(
                        f"{dataset_name}/{model_type}/{record.variant}: test_acc={record.test_acc_mean:.4f} +/- {record.test_acc_std:.4f}."
                    )
                    if records:
                        write_summary_csv(records, out_dir / "summary.partial.csv")
                        (out_dir / "summary.partial.json").write_text(
                            json.dumps([asdict(item) for item in records], indent=2),
                            encoding="utf-8",
                        )
        except Exception as exc:
            failures.append({"dataset": dataset_name, "message": str(exc)})
            process_log.append(f"{dataset_name}: FAILED/SKIPPED: {exc}")

    if not records:
        raise RuntimeError(f"no successful runs; failures={failures}")

    summary_csv = out_dir / "summary.csv"
    summary_json = out_dir / "summary.json"
    write_summary_csv(records, summary_csv)
    summary_json.write_text(json.dumps([asdict(record) for record in records], indent=2), encoding="utf-8")
    report_path = write_report(records, process_log, args, out_dir, failures)
    print(f"Saved summary CSV to {summary_csv}")
    print(f"Saved summary JSON to {summary_json}")
    print(f"Saved report to {report_path}")
    if failures:
        print("Failures/skips:")
        for failure in failures:
            print(f"  {failure['dataset']}: {failure['message']}")


if __name__ == "__main__":
    main()
