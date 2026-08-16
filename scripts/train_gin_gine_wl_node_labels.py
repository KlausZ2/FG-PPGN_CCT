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
from torch_geometric.nn import (
    GATConv,
    GCNConv,
    GINEConv,
    GINConv,
    GraphConv,
    PNAConv,
    SAGEConv,
    global_add_pool,
    global_mean_pool,
    global_sort_pool,
)
from torch_geometric.utils import degree

from run_recent_gnn_datasets import kernel_from_features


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


def mask_node_features(x: torch.Tensor | None, mask_labels: set[int] | None) -> torch.Tensor | None:
    if x is None or not mask_labels:
        return x
    masked_x = x.clone()
    if masked_x.dim() == 1:
        labels = masked_x.long()
        mask = torch.zeros_like(labels, dtype=torch.bool)
        for label in mask_labels:
            mask |= labels == int(label)
        masked_x[mask] = -1
        return masked_x

    row_is_binary = torch.all((masked_x == 0) | (masked_x == 1), dim=1)
    row_sum = masked_x.sum(dim=1)
    row_is_one_hot = row_is_binary & torch.isclose(row_sum, torch.ones_like(row_sum), atol=1.0e-6)
    labels = torch.argmax(masked_x, dim=1)
    mask = row_is_one_hot & torch.zeros(labels.shape, dtype=torch.bool, device=labels.device)
    for label in mask_labels:
        mask |= row_is_one_hot & (labels == int(label))
    masked_x[mask] = 0
    return masked_x


def build_labeled_graph(data, node_label_mask: set[int] | None = None) -> dict:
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
        x = mask_node_features(data.x, node_label_mask).detach().cpu()
        if x.dim() == 1:
            x = x.view(-1, 1)
        labels = tuple(node_label_signature(x[idx]) for idx in range(n))
    return {"adj": {node: sorted(neighbors) for node, neighbors in adj.items()}, "labels": labels}


def graph_nodes(graph: dict) -> list[int]:
    return sorted(graph["adj"])


def graph_size(graph: dict) -> int:
    return len(graph["adj"])


def connected_components_count(graph: dict) -> int:
    unseen = set(graph_nodes(graph))
    components = 0
    while unseen:
        components += 1
        stack = [unseen.pop()]
        while stack:
            node = stack.pop()
            for neighbor in graph["adj"][node]:
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
    return components


def edge_count(graph: dict) -> int:
    return sum(len(neighbors) for neighbors in graph["adj"].values()) // 2


def triangle_count(graph: dict) -> int:
    adjacency = {node: set(neighbors) for node, neighbors in graph["adj"].items()}
    count = 0
    for u in graph_nodes(graph):
        for v in adjacency[u]:
            if u < v:
                count += sum(1 for w in adjacency[u].intersection(adjacency[v]) if v < w)
    return count


def structural_stats(graphs: list[dict]) -> tuple[np.ndarray, list[str], list[dict[str, float]]]:
    names = ["components", "nodes", "triangles", "cycle_rank"]
    rows = []
    summaries: list[dict[str, float]] = []
    for graph in graphs:
        nodes = graph_size(graph)
        components = connected_components_count(graph)
        triangles = triangle_count(graph)
        cycles = max(0, edge_count(graph) - nodes + components)
        row = [components, nodes, triangles, cycles]
        rows.append(row)
        summaries.append({name: float(value) for name, value in zip(names, row)})
    return np.asarray(rows, dtype=np.float64), names, summaries


def pair_feature_bundle(
    kernels: list[np.ndarray],
    kernel_names: list[str],
    stats: np.ndarray,
    stat_names: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    features: list[np.ndarray] = []
    names: list[str] = []
    for kernel_name, kernel in zip(kernel_names, kernels):
        features.append(np.asarray(kernel, dtype=np.float64))
        names.append(kernel_name)

    transforms = {
        "components": lambda values: values,
        "nodes": lambda values: np.log(np.maximum(values, 1.0)),
        "triangles": lambda values: values,
        "cycle_rank": lambda values: values,
    }
    display_names = {
        "components": "|cc_i-cc_j|",
        "nodes": "|log n_i-log n_j|",
        "triangles": "|tri_i-tri_j|",
        "cycle_rank": "|cycle_i-cycle_j|",
    }
    for col, stat_name in enumerate(stat_names):
        values = transforms[stat_name](stats[:, col].astype(np.float64))
        features.append(np.abs(values[:, None] - values[None, :]))
        names.append(display_names[stat_name])

    raw = np.stack(features, axis=-1)
    normalized = raw.copy()
    n = raw.shape[0]
    valid = ~np.eye(n, dtype=bool) if n > 1 else np.ones((n, n), dtype=bool)
    for col in range(raw.shape[-1]):
        values = raw[:, :, col][valid]
        mean = float(np.mean(values)) if values.size else 0.0
        std = float(np.std(values)) if values.size else 0.0
        if std < 1.0e-12:
            normalized[:, :, col] = raw[:, :, col] - mean
        else:
            normalized[:, :, col] = (raw[:, :, col] - mean) / std
    return raw.astype(np.float32), normalized.astype(np.float32), names


def resolve_soft_wl_device(requested: str, no_cuda: bool) -> torch.device:
    if requested == "cpu" or no_cuda:
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--soft-wl-device cuda requested but torch.cuda.is_available() is false")
    if requested == "cuda" or torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def index_wl_feature_counts(
    features: list[dict[tuple[int, int], int]],
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, list[tuple[int, int]]]:
    color_to_id: dict[tuple[int, int], int] = {}
    color_keys: list[tuple[int, int]] = []
    total_counts: list[float] = []
    graph_ids: list[np.ndarray] = []
    graph_weights: list[np.ndarray] = []

    for feature in features:
        ids: list[int] = []
        weights: list[float] = []
        for key, count in feature.items():
            if count <= 0:
                continue
            color_id = color_to_id.get(key)
            if color_id is None:
                color_id = len(color_keys)
                color_to_id[key] = color_id
                color_keys.append(key)
                total_counts.append(0.0)
            ids.append(color_id)
            weight = float(count)
            weights.append(weight)
            total_counts[color_id] += weight
        graph_ids.append(np.asarray(ids, dtype=np.int64))
        graph_weights.append(np.asarray(weights, dtype=np.float32))

    return graph_ids, graph_weights, np.asarray(total_counts, dtype=np.float32), color_keys


def sample_soft_wl_pairs(
    graph_ids: list[np.ndarray],
    graph_weights: list[np.ndarray],
    *,
    samples_per_graph: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if samples_per_graph <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    left_parts: list[np.ndarray] = []
    right_parts: list[np.ndarray] = []
    for ids, weights in zip(graph_ids, graph_weights):
        if ids.size < 2:
            continue
        probs = weights.astype(np.float64)
        probs = probs / np.sum(probs)
        left = rng.choice(ids, size=samples_per_graph, replace=True, p=probs)
        right = rng.choice(ids, size=samples_per_graph, replace=True, p=probs)
        same = left == right
        attempts = 0
        while np.any(same) and attempts < 3:
            right[same] = rng.choice(ids, size=int(np.sum(same)), replace=True, p=probs)
            same = left == right
            attempts += 1
        keep = left != right
        if np.any(keep):
            left_parts.append(left[keep])
            right_parts.append(right[keep])

    if not left_parts:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(left_parts).astype(np.int64), np.concatenate(right_parts).astype(np.int64)


def initialize_soft_wl_embeddings(
    embedding: nn.Embedding,
    *,
    init_mode: str,
) -> dict:
    num_colors, dim = embedding.weight.shape
    metadata = {
        "init_mode": init_mode,
        "initial_distance": "random normal",
    }
    with torch.no_grad():
        if init_mode == "normal":
            nn.init.normal_(embedding.weight, mean=0.0, std=1.0 / math.sqrt(dim))
        elif init_mode == "equal":
            embedding.weight.fill_(1.0 / math.sqrt(dim))
            metadata["initial_distance"] = "all color embeddings identical unit vectors; pairwise distance is exactly 0"
        elif init_mode == "simplex":
            if num_colors == 1:
                embedding.weight.fill_(1.0 / math.sqrt(dim))
                metadata["initial_distance"] = "single color"
            elif num_colors > dim + 1:
                raise ValueError(
                    f"--soft-wl-init-mode simplex requires soft_wl_dim >= num_colors - 1; "
                    f"got dim={dim}, num_colors={num_colors}"
                )
            else:
                centered = torch.eye(num_colors, dtype=embedding.weight.dtype, device=embedding.weight.device)
                centered = centered - (1.0 / float(num_colors))
                eigvals, eigvecs = torch.linalg.eigh(centered)
                basis = eigvecs[:, eigvals > 0.5]
                coords = centered @ basis
                coords = F.normalize(coords, dim=-1, eps=1.0e-12)
                embedding.weight.zero_()
                embedding.weight[:, : coords.size(1)] = coords
                metadata["initial_distance"] = (
                    "regular simplex unit vectors; all distinct-color distances are equal"
                )
        elif init_mode == "orthogonal":
            if num_colors > dim:
                raise ValueError(
                    f"--soft-wl-init-mode orthogonal requires soft_wl_dim >= num_colors for trained embeddings; "
                    f"got dim={dim}, num_colors={num_colors}. For --soft-wl-epochs 0, the code uses an "
                    "implicit orthogonal basis and does not require this dimension."
                )
            embedding.weight.zero_()
            embedding.weight[:, :num_colors] = torch.eye(
                num_colors,
                dtype=embedding.weight.dtype,
                device=embedding.weight.device,
            )
            metadata["initial_distance"] = (
                "orthonormal unit basis; distinct-color dot products are exactly 0"
            )
        else:
            raise ValueError(f"unknown soft WL init mode: {init_mode}")
    return metadata


def soft_wl_dot_product_stats(
    embedding: nn.Embedding,
    *,
    seed: int,
    max_pairs: int = 1_000_000,
) -> dict:
    num_colors, dim = embedding.weight.shape
    theoretical_std = 1.0 / math.sqrt(float(dim))
    if num_colors < 2:
        return {
            "random_dot_mean": 0.0,
            "random_dot_std": float(theoretical_std),
            "random_dot_pairs": 0,
            "random_dot_exact": False,
            "random_dot_theoretical_std": float(theoretical_std),
            "match_threshold_tau": float(theoretical_std),
            "match_threshold_rule": "mean + 1 std of random unit color-vector dot products; theoretical fallback for <2 colors",
        }

    with torch.no_grad():
        unit = F.normalize(embedding.weight.detach(), dim=-1, eps=1.0e-12)
        total_ordered_pairs = int(num_colors) * int(num_colors - 1)
        if total_ordered_pairs <= max_pairs:
            dots = torch.matmul(unit, unit.t())
            off_diag = ~torch.eye(num_colors, dtype=torch.bool, device=unit.device)
            values = dots[off_diag]
            exact = True
        else:
            generator = torch.Generator(device=unit.device)
            generator.manual_seed(int(seed))
            pair_count = int(max_pairs)
            left = torch.randint(num_colors, (pair_count,), generator=generator, device=unit.device)
            right = torch.randint(num_colors - 1, (pair_count,), generator=generator, device=unit.device)
            right = right + (right >= left).long()
            values = torch.sum(unit[left] * unit[right], dim=-1)
            exact = False

        mean = float(values.mean().detach().cpu()) if values.numel() else 0.0
        std = float(values.std(unbiased=False).detach().cpu()) if values.numel() else float(theoretical_std)
        tau = mean + std

    return {
        "random_dot_mean": mean,
        "random_dot_std": std,
        "random_dot_pairs": int(values.numel()),
        "random_dot_exact": bool(exact),
        "random_dot_theoretical_std": float(theoretical_std),
        "match_threshold_tau": float(tau),
        "match_threshold_rule": "mean + 1 std of random unit color-vector dot products",
    }


def train_soft_wl_color_embeddings(
    graph_ids: list[np.ndarray],
    graph_weights: list[np.ndarray],
    total_counts: np.ndarray,
    *,
    dim: int,
    epochs: int,
    samples_per_graph: int,
    negative_samples: int,
    batch_size: int,
    lr: float,
    temperature: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
    init_mode: str,
) -> tuple[torch.Tensor, dict]:
    num_colors = int(total_counts.shape[0])
    if num_colors == 0:
        raise RuntimeError("cannot train soft WL embeddings without colors")
    if dim <= 0:
        raise ValueError("--soft-wl-dim must be positive")

    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    embedding = nn.Embedding(num_colors, dim, device=device)
    init_metadata = initialize_soft_wl_embeddings(embedding, init_mode=init_mode)
    dot_metadata = soft_wl_dot_product_stats(embedding, seed=seed + 7919)
    rng = np.random.default_rng(seed)

    counts = np.maximum(total_counts.astype(np.float64), 1.0e-12)
    neg_probs = np.power(counts, 0.75)
    neg_probs = neg_probs / np.sum(neg_probs)
    neg_probs_t = torch.tensor(neg_probs, dtype=torch.float32, device=device)
    multinomial_category_limit = 2**24
    neg_cdf_t = None
    negative_sampler = "torch.multinomial"
    if num_colors > multinomial_category_limit:
        neg_cdf_t = torch.cumsum(neg_probs_t.to(torch.float64), dim=0)
        neg_cdf_t[-1] = 1.0
        negative_sampler = "cdf_searchsorted"

    optimizer = torch.optim.AdamW(embedding.parameters(), lr=lr, weight_decay=weight_decay)
    temp = max(float(temperature), 1.0e-6)
    negative_samples = max(0, int(negative_samples))
    batch_size = max(1, int(batch_size))
    loss_value = 0.0
    total_positive_pairs = 0
    start = time.time()

    if num_colors > 1 and epochs > 0 and samples_per_graph > 0:
        for epoch in range(epochs):
            left, right = sample_soft_wl_pairs(
                graph_ids,
                graph_weights,
                samples_per_graph=samples_per_graph,
                rng=rng,
            )
            if left.size == 0:
                break
            total_positive_pairs += int(left.size)
            permutation = rng.permutation(left.size)
            for offset in range(0, left.size, batch_size):
                batch_idx = permutation[offset : offset + batch_size]
                src = torch.as_tensor(left[batch_idx], dtype=torch.long, device=device)
                dst = torch.as_tensor(right[batch_idx], dtype=torch.long, device=device)
                src_emb = embedding(src)
                dst_emb = embedding(dst)
                pos_logits = torch.sum(src_emb * dst_emb, dim=-1) / temp
                loss = -F.logsigmoid(pos_logits).mean()
                if negative_samples > 0:
                    num_neg = int(src.numel()) * negative_samples
                    if neg_cdf_t is None:
                        neg = torch.multinomial(
                            neg_probs_t,
                            num_samples=num_neg,
                            replacement=True,
                            generator=generator,
                        )
                    else:
                        draws = torch.rand(num_neg, dtype=neg_cdf_t.dtype, device=device, generator=generator)
                        neg = torch.searchsorted(neg_cdf_t, draws, right=False).clamp_(max=num_colors - 1)
                    neg = neg.view(-1, negative_samples)
                    neg_emb = embedding(neg)
                    neg_logits = torch.sum(src_emb.unsqueeze(1) * neg_emb, dim=-1) / temp
                    loss = loss - F.logsigmoid(-neg_logits).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_value = float(loss.detach().cpu())

    with torch.no_grad():
        emb = F.normalize(embedding.weight.detach(), dim=-1, eps=1.0e-12)
    metadata = {
        "num_colors": num_colors,
        "dim": int(dim),
        "epochs": int(epochs),
        "samples_per_graph": int(samples_per_graph),
        "negative_samples": int(negative_samples),
        "negative_sampler": negative_sampler,
        "batch_size": int(batch_size),
        "lr": float(lr),
        "temperature": float(temperature),
        "weight_decay": float(weight_decay),
        "seed": int(seed),
        "device": str(device),
        **init_metadata,
        **dot_metadata,
        "positive_pairs_sampled": int(total_positive_pairs),
        "final_loss": float(loss_value),
        "seconds": float(time.time() - start),
    }
    return emb, metadata


def soft_wl_kernel_from_features(
    features: list[dict[tuple[int, int], int]],
    *,
    dim: int,
    alpha: float,
    epochs: int,
    samples_per_graph: int,
    negative_samples: int,
    batch_size: int,
    lr: float,
    temperature: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
    init_mode: str = "normal",
) -> tuple[np.ndarray, np.ndarray, dict]:
    graph_ids, graph_weights, total_counts, color_keys = index_wl_feature_counts(features)
    if init_mode == "orthogonal" and int(epochs) == 0:
        hard_raw_kernel, hard_norm_kernel = kernel_from_features(features)
        metadata = {
            "num_colors": int(total_counts.shape[0]),
            "dim": int(total_counts.shape[0]),
            "requested_dim": int(dim),
            "effective_dim": int(total_counts.shape[0]),
            "alpha": float(alpha),
            "epochs": 0,
            "samples_per_graph": int(samples_per_graph),
            "negative_samples": int(max(0, negative_samples)),
            "batch_size": int(max(1, batch_size)),
            "lr": float(lr),
            "temperature": float(temperature),
            "weight_decay": float(weight_decay),
            "seed": int(seed),
            "device": str(device),
            "init_mode": init_mode,
            "initial_distance": "implicit orthonormal unit basis; distinct-color dot products are exactly 0",
            "hard_equivalent": True,
            "embedding_materialized": False,
            "kernel": "hard normalized WL color-count cosine from an implicit orthogonal color basis",
            "positive_pairs_sampled": 0,
            "final_loss": 0.0,
            "seconds": 0.0,
            "graph_feature_nnz": int(sum(ids.size for ids in graph_ids)),
        }
        return (
            hard_raw_kernel.astype(np.float32),
            hard_norm_kernel.astype(np.float32),
            metadata,
        )
    emb, metadata = train_soft_wl_color_embeddings(
        graph_ids,
        graph_weights,
        total_counts,
        dim=dim,
        epochs=epochs,
        samples_per_graph=samples_per_graph,
        negative_samples=negative_samples,
        batch_size=batch_size,
        lr=lr,
        temperature=temperature,
        weight_decay=weight_decay,
        seed=seed,
        device=device,
        init_mode=init_mode,
    )

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    values: list[np.ndarray] = []
    for row_idx, (ids, weights) in enumerate(zip(graph_ids, graph_weights)):
        if ids.size == 0:
            continue
        rows.append(np.full(ids.shape, row_idx, dtype=np.int64))
        cols.append(ids)
        values.append(weights.astype(np.float32))

    n = len(features)
    num_colors = len(color_keys)
    if rows:
        row_idx = np.concatenate(rows)
        col_idx = np.concatenate(cols)
        vals = np.concatenate(values)
        indices = torch.tensor(np.vstack([row_idx, col_idx]), dtype=torch.long, device=device)
        value_t = torch.tensor(vals, dtype=torch.float32, device=device)
        counts = torch.sparse_coo_tensor(indices, value_t, size=(n, num_colors), device=device).coalesce()
        graph_repr = torch.sparse.mm(counts, emb)
    else:
        graph_repr = torch.zeros((n, emb.size(1)), dtype=torch.float32, device=device)

    graph_repr = F.normalize(graph_repr, dim=-1, eps=1.0e-12)
    dot = torch.matmul(graph_repr, graph_repr.t()).clamp(-1.0, 1.0)
    tau = float(metadata.get("match_threshold_tau", 1.0 / math.sqrt(float(emb.size(1)))))
    denom = max(1.0e-6, 1.0 - tau)
    matched = float(alpha) * F.relu((dot - tau) / denom)
    matched = matched.clamp(0.0, 1.0)
    matched.fill_diagonal_(1.0)
    raw_kernel = dot.detach().cpu().numpy().astype(np.float32)
    norm_kernel = matched.detach().cpu().numpy().astype(np.float32)
    metadata["alpha"] = float(alpha)
    metadata["kernel"] = "thresholded graph color-embedding dot product"
    metadata["kernel_formula"] = "K_ii=1; K_ij=alpha*max(0,(dot(s_i,s_j)-tau)/(1-tau)) for i!=j"
    metadata["graph_embedding"] = "s_G = normalize(sum_c count_G(c) e_c)"
    metadata["graph_feature_nnz"] = int(sum(ids.size for ids in graph_ids))
    return raw_kernel, norm_kernel, metadata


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


def analyze_kernel(K: np.ndarray, labels: np.ndarray, kernel_name: str, pair_mask: np.ndarray | None = None) -> dict:
    same = []
    diff = []
    n = len(labels)
    for i in range(n):
        for j in range(i + 1, n):
            if pair_mask is not None and not bool(pair_mask[i, j]):
                continue
            if labels[i] == labels[j]:
                same.append(K[i, j])
            else:
                diff.append(K[i, j])
    same = np.asarray(same, dtype=float)
    diff = np.asarray(diff, dtype=float)
    mean_same = float(np.mean(same)) if len(same) else math.nan
    mean_diff = float(np.mean(diff)) if len(diff) else math.nan
    p_value = math.nan
    if len(same) and len(diff):
        from scipy import stats

        _, p_value = stats.ttest_ind(same, diff, equal_var=False)
        p_value = float(p_value)
    return {
        "kernel": kernel_name,
        "same_count": int(len(same)),
        "diff_count": int(len(diff)),
        "same_mean": mean_same,
        "diff_mean": mean_diff,
        "mean_diff": mean_same - mean_diff,
        "ratio": mean_same / mean_diff if mean_diff else math.nan,
        "p_value": p_value,
    }


def covariance_matrix(
    K: np.ndarray,
    labels: np.ndarray,
    pair_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    unique = np.unique(labels)
    cov = np.zeros((len(unique), len(unique)), dtype=float)
    for i, label_i in enumerate(unique):
        idx_i = np.where(labels == label_i)[0]
        for j, label_j in enumerate(unique):
            idx_j = np.where(labels == label_j)[0]
            values = K[np.ix_(idx_i, idx_j)]
            if pair_mask is not None:
                valid = pair_mask[np.ix_(idx_i, idx_j)]
                values = values[valid]
            cov[i, j] = float(np.mean(values)) if np.size(values) else math.nan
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
    finite_values = all_values[np.isfinite(all_values)]
    if finite_values.size == 0:
        finite_values = np.asarray([0.0, 1.0], dtype=float)
    vmin = float(np.min(finite_values))
    vmax = float(np.max(finite_values))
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
        sortpool_k: int = 30,
        pna_deg: torch.Tensor | None = None,
        gat_heads: int = 4,
    ) -> None:
        super().__init__()
        self.model_type = model_type
        self.dropout = dropout
        self.pooling = pooling
        self.sortpool_k = sortpool_k
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for layer_idx in range(num_layers):
            layer_in = in_dim if layer_idx == 0 else hidden_dim
            if model_type == "gin":
                mlp = make_mlp(layer_in, hidden_dim)
                conv = GINConv(mlp)
            elif model_type == "gine":
                mlp = make_mlp(layer_in, hidden_dim)
                conv = GINEConv(mlp, edge_dim=edge_dim)
            elif model_type == "dgcnn":
                conv = GraphConv(layer_in, hidden_dim)
            elif model_type == "gcn":
                conv = GCNConv(layer_in, hidden_dim)
            elif model_type == "graphsage":
                conv = SAGEConv(layer_in, hidden_dim)
            elif model_type == "gat":
                heads = max(1, int(gat_heads))
                if hidden_dim % heads != 0:
                    raise ValueError(f"hidden_dim={hidden_dim} must be divisible by gat_heads={heads}")
                conv = GATConv(layer_in, hidden_dim // heads, heads=heads, dropout=dropout, concat=True)
            elif model_type == "pna":
                if pna_deg is None:
                    raise ValueError("PNA requires a training-fold degree histogram")
                conv = PNAConv(
                    layer_in,
                    hidden_dim,
                    aggregators=["mean", "min", "max", "std"],
                    scalers=["identity", "amplification", "attenuation"],
                    deg=pna_deg,
                    towers=1,
                    pre_layers=1,
                    post_layers=1,
                    divide_input=False,
                )
            else:
                raise ValueError(f"unknown model type: {model_type}")
            self.convs.append(conv)
            self.norms.append(nn.BatchNorm1d(hidden_dim))

        graph_dim = sortpool_k * hidden_dim * num_layers if model_type == "dgcnn" else hidden_dim
        self.classifier = nn.Sequential(
            nn.Linear(graph_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.projector = nn.Sequential(
            nn.Linear(graph_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, projection_dim),
        )

    def forward(self, batch):
        x = batch.x
        edge_attr = getattr(batch, "edge_attr", None)
        layer_outputs = []
        for conv, norm in zip(self.convs, self.norms):
            if self.model_type == "gine":
                x = conv(x, batch.edge_index, edge_attr)
            else:
                x = conv(x, batch.edge_index)
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            if self.model_type == "dgcnn":
                layer_outputs.append(x)

        if self.model_type == "dgcnn":
            h = global_sort_pool(torch.cat(layer_outputs, dim=-1), batch.batch, self.sortpool_k)
        elif self.pooling == "mean":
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
        kernel_pair_masks: torch.Tensor | None,
        pair_features: torch.Tensor | None,
        affinity_mode: str,
        affinity_hidden_dim: int,
        affinity_dropout: float,
        affinity_supervision_weight: float,
        tau: float,
        wl_tau: float,
        hard_logit_boost: float,
        hard_margin: float,
        hard_margin_weight: float,
        negative_schemes: Iterable[str] | None = None,
        negative_noise_std: float = 0.05,
        negative_noise_samples: int = 1,
        negative_noise_max_ratio: float = 0.5,
        random_negative_weight: float = 0.2,
        hard_negative_noise_weight: float = 0.2,
        dimdrop_negative_weight: float = 0.2,
        projected_negative_weight: float = 0.2,
        projected_negative_alpha: float = 0.05,
        projected_negative_beta: float = 0.25,
        projected_negative_semantic_margin: float = 0.0,
        dimdrop_top_frac: float = 0.25,
        dimdrop_loss_margin: float = 0.02,
        independent_noise_multiplier: float = 3.0,
        adaptive_important_noise_multiplier: float = 2.0,
        adaptive_unimportant_noise_multiplier: float = 0.25,
        balanced_mixup_alpha: float = 0.2,
        balanced_mixup_noise_std: float = 0.0,
        ambiguous_negative_suppression: float = 0.5,
        reliable_negative_power: float = 1.0,
        reliable_negative_floor: float = 0.05,
        reliable_prototype_weight: float = 0.5,
        reliable_uniformity_weight: float = 1.0,
        reliable_prototype_temperature: float = 0.2,
        anchor_gate_temperature: float = 0.1,
        negative_anchor_budget: float = 0.05,
    ) -> None:
        super().__init__()
        self.register_buffer("kernels", kernels.float())
        self.register_buffer("class_scalers", class_scalers.float())
        self.register_buffer("hard_thresholds", hard_thresholds.float())
        if kernel_pair_masks is not None:
            self.register_buffer("kernel_pair_masks", kernel_pair_masks.bool())
        else:
            self.kernel_pair_masks = None
        if pair_features is not None:
            self.register_buffer("pair_features", pair_features.float())
        else:
            self.pair_features = None
        self.affinity_mode = affinity_mode
        self.affinity_supervision_weight = affinity_supervision_weight
        self.tau = tau
        self.wl_tau = wl_tau
        self.hard_logit_boost = hard_logit_boost
        self.hard_margin = hard_margin
        self.hard_margin_weight = hard_margin_weight
        self.negative_schemes = {str(item).lower() for item in (negative_schemes or [])}
        self.negative_noise_std = float(negative_noise_std)
        self.negative_noise_samples = max(1, int(negative_noise_samples))
        self.negative_noise_max_ratio = max(0.0, float(negative_noise_max_ratio))
        self.random_negative_weight = float(random_negative_weight)
        self.hard_negative_noise_weight = float(hard_negative_noise_weight)
        self.dimdrop_negative_weight = float(dimdrop_negative_weight)
        self.projected_negative_weight = float(projected_negative_weight)
        self.projected_negative_alpha = max(0.0, float(projected_negative_alpha))
        self.projected_negative_beta = min(0.499999, max(0.0, float(projected_negative_beta)))
        self.projected_negative_semantic_margin = max(0.0, float(projected_negative_semantic_margin))
        self.dimdrop_top_frac = min(1.0, max(0.0, float(dimdrop_top_frac)))
        self.dimdrop_loss_margin = float(dimdrop_loss_margin)
        self.independent_noise_multiplier = max(1.0, float(independent_noise_multiplier))
        self.adaptive_important_noise_multiplier = max(0.0, float(adaptive_important_noise_multiplier))
        self.adaptive_unimportant_noise_multiplier = max(0.0, float(adaptive_unimportant_noise_multiplier))
        self.balanced_mixup_alpha = min(0.499999, max(0.0, float(balanced_mixup_alpha)))
        self.balanced_mixup_noise_std = max(0.0, float(balanced_mixup_noise_std))
        self.ambiguous_negative_suppression = min(1.0, max(0.0, float(ambiguous_negative_suppression)))
        self.reliable_negative_power = max(0.0, float(reliable_negative_power))
        self.reliable_negative_floor = min(1.0, max(0.0, float(reliable_negative_floor)))
        self.reliable_prototype_weight = max(0.0, float(reliable_prototype_weight))
        self.reliable_uniformity_weight = max(0.0, float(reliable_uniformity_weight))
        self.reliable_prototype_temperature = max(1.0e-6, float(reliable_prototype_temperature))
        self.anchor_gate_temperature = max(1.0e-6, float(anchor_gate_temperature))
        self.negative_anchor_budget = max(0.0, float(negative_anchor_budget))
        self.affinity_mlp: nn.Module | None = None
        if affinity_mode == "learned":
            if self.pair_features is None:
                raise ValueError("learned affinity mode requires pair_features")
            in_dim = int(self.pair_features.size(-1))
            self.affinity_mlp = nn.Sequential(
                nn.Linear(in_dim, affinity_hidden_dim),
                nn.ReLU(),
                nn.Dropout(affinity_dropout),
                nn.Linear(affinity_hidden_dim, 1),
            )

    def _noise_margin_loss(
        self,
        z: torch.Tensor,
        pair_weights: torch.Tensor,
        zero: torch.Tensor,
        *,
        dim_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float]:
        weights = pair_weights.float().clamp(min=0.0)
        weights = weights.masked_fill(torch.eye(z.size(0), dtype=torch.bool, device=z.device), 0.0)
        if weights.detach().sum().item() <= 1.0e-12 or self.negative_noise_std <= 0.0:
            return zero, 0.0

        anchor = z[:, None, :]
        target = z[None, :, :]
        dist = torch.linalg.norm(anchor - target, dim=-1).clamp_min(1.0e-12)
        total = zero
        denom = weights.sum() + 1.0e-12
        for _ in range(self.negative_noise_samples):
            noise = torch.randn_like(target.expand(z.size(0), -1, -1)) * self.negative_noise_std
            if dim_mask is not None and dim_mask.any():
                scale = torch.ones(z.size(-1), dtype=z.dtype, device=z.device)
                scale[dim_mask] = self.independent_noise_multiplier
                noise = noise * scale.view(1, 1, -1)
            if self.negative_noise_max_ratio > 0.0:
                noise_norm = torch.linalg.norm(noise, dim=-1, keepdim=True).clamp_min(1.0e-12)
                max_norm = (self.negative_noise_max_ratio * dist).unsqueeze(-1)
                noise = noise * torch.minimum(torch.ones_like(noise_norm), max_norm / noise_norm)
            noisy_target = F.normalize(target + noise, dim=-1)
            cosine = (anchor * noisy_target).sum(dim=-1)
            margin_violation = F.relu(cosine - self.hard_margin).pow(2)
            total = total + (weights * margin_violation).sum() / denom
        return total / float(self.negative_noise_samples), float(weights.detach().sum().cpu())

    def _supervised_contrastive_proxy(
        self,
        z: torch.Tensor,
        valid: torch.Tensor,
        pos_mask: torch.Tensor,
        zero: torch.Tensor,
    ) -> torch.Tensor:
        logits = ((z @ z.t()) / self.tau).masked_fill(~valid, -1.0e9)
        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        pos_scores = pos_mask.float()
        pos_norm = pos_scores.sum(dim=1, keepdim=True)
        usable = pos_norm.squeeze(1) > 1.0e-12
        if not usable.any():
            return zero
        q = pos_scores / (pos_norm + 1.0e-12)
        return (-(q * log_prob).sum(dim=1))[usable].mean()

    def _dimension_drop_mask(
        self,
        z: torch.Tensor,
        valid: torch.Tensor,
        pos_mask: torch.Tensor,
        zero: torch.Tensor,
    ) -> torch.Tensor:
        dim = int(z.size(-1))
        if dim <= 1:
            return torch.zeros(dim, dtype=torch.bool, device=z.device)
        base_loss = self._supervised_contrastive_proxy(z, valid, pos_mask, zero).detach()
        scores = []
        for col in range(dim):
            dropped = z.clone()
            dropped[:, col] = 0.0
            dropped = F.normalize(dropped, dim=-1)
            dropped_loss = self._supervised_contrastive_proxy(dropped, valid, pos_mask, zero).detach()
            scores.append(dropped_loss - base_loss)
        score_tensor = torch.stack(scores)
        mask = score_tensor > self.dimdrop_loss_margin
        min_count = max(1, int(math.ceil(dim * self.dimdrop_top_frac))) if self.dimdrop_top_frac > 0.0 else 0
        if min_count > 0 and int(mask.sum().detach().cpu()) < min_count:
            top_count = min(min_count, dim)
            top_idx = torch.topk(score_tensor, k=top_count).indices
            mask = torch.zeros(dim, dtype=torch.bool, device=z.device)
            mask[top_idx] = True
        return mask

    def _adaptive_dimension_scale(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        valid: torch.Tensor,
        pos_mask: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dim = int(z.size(-1))
        device = z.device
        if dim <= 1:
            scale = torch.ones(dim, dtype=z.dtype, device=device)
            return scale, torch.zeros(dim, dtype=torch.bool, device=device)

        with torch.no_grad():
            labels = y.view(-1).long()
            classes = torch.unique(labels)
            global_mean = z.mean(dim=0)
            between = torch.zeros(dim, dtype=z.dtype, device=device)
            within = torch.zeros(dim, dtype=z.dtype, device=device)
            for label in classes:
                class_z = z[labels == label]
                if class_z.numel() == 0:
                    continue
                class_mean = class_z.mean(dim=0)
                between = between + float(class_z.size(0)) * (class_mean - global_mean).pow(2)
                within = within + (class_z - class_mean).pow(2).sum(dim=0)
            fisher = between / (within + 1.0e-6)
            centered = z - global_mean
            variance = centered.pow(2).mean(dim=0)
            normed = centered / centered.pow(2).mean(dim=0).sqrt().clamp_min(1.0e-6)
            corr = (normed.t() @ normed).abs() / max(1, int(z.size(0)))
            corr.fill_diagonal_(0.0)
            independence = variance * (1.0 - corr.max(dim=1).values.clamp(max=1.0))

        drop_mask = self._dimension_drop_mask(z, valid, pos_mask, zero)
        drop_score = drop_mask.to(dtype=z.dtype)

        def normalize_score(values: torch.Tensor) -> torch.Tensor:
            values = torch.nan_to_num(values.detach(), nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
            denom = values.max().clamp_min(1.0e-12)
            return values / denom

        score = normalize_score(fisher) + normalize_score(independence) + drop_score
        top_count = max(1, int(math.ceil(dim * max(self.dimdrop_top_frac, 0.0))))
        top_count = min(top_count, dim)
        top_idx = torch.topk(score, k=top_count).indices
        important = torch.zeros(dim, dtype=torch.bool, device=device)
        important[top_idx] = True
        scale = torch.full(
            (dim,),
            self.adaptive_unimportant_noise_multiplier,
            dtype=z.dtype,
            device=device,
        )
        scale[important] = self.adaptive_important_noise_multiplier
        return scale, important

    def _projected_filtered_noise_loss(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        neg_mask: torch.Tensor,
        pair_weights: torch.Tensor,
        zero: torch.Tensor,
        *,
        metric_prefix: str,
        dim_mask: torch.Tensor | None = None,
        dim_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        metrics = {
            metric_prefix: 0.0,
            f"{metric_prefix}_pairs": 0.0,
            f"{metric_prefix}_accept_rate": 0.0,
        }
        weights = pair_weights.float().clamp(min=0.0) * neg_mask.float()
        weights = weights.masked_fill(torch.eye(z.size(0), dtype=torch.bool, device=z.device), 0.0)
        if weights.detach().sum().item() <= 1.0e-12 or self.projected_negative_beta <= 0.0:
            return zero, metrics
        if self.projected_negative_alpha <= 0.0 and self.negative_noise_std <= 0.0:
            return zero, metrics

        with torch.no_grad():
            labels = y.view(-1).long()
            z_base = z.detach()
            pair_dist = torch.cdist(z_base, z_base, p=2)
            inf = torch.full_like(pair_dist, float("inf"))
            cross_dist = torch.where(neg_mask, pair_dist, inf)
            min_cross = cross_dist.min(dim=1).values
            min_cross = torch.where(torch.isfinite(min_cross), min_cross, torch.zeros_like(min_cross))
            target_radius = (self.projected_negative_beta * min_cross).view(1, -1)

            anchor = z_base[:, None, :]
            target = z_base[None, :, :]
            base_dist = torch.linalg.norm(anchor - target, dim=-1).clamp_min(1.0e-12)
            direction = (anchor - target) / base_dist.unsqueeze(-1)
            if dim_mask is not None and dim_mask.any():
                dim_scale = dim_mask.to(dtype=z.dtype, device=z.device).view(1, 1, -1)
                direction = direction * dim_scale
                direction_norm = torch.linalg.norm(direction, dim=-1, keepdim=True)
                direction = torch.where(
                    direction_norm > 1.0e-12,
                    direction / direction_norm.clamp_min(1.0e-12),
                    torch.zeros_like(direction),
                )
            elif dim_scale is not None:
                direction = direction * dim_scale.to(dtype=z.dtype, device=z.device).view(1, 1, -1)
                direction_norm = torch.linalg.norm(direction, dim=-1, keepdim=True)
                direction = torch.where(
                    direction_norm > 1.0e-12,
                    direction / direction_norm.clamp_min(1.0e-12),
                    torch.zeros_like(direction),
                )
            source_mask = (weights > 1.0e-12) & (target_radius > 1.0e-12)
            source_candidates = float(source_mask.sum().detach().cpu())

        total = zero
        accepted_weight = 0.0
        accepted_count = 0.0
        candidate_count = source_candidates * float(self.negative_noise_samples)
        for _ in range(self.negative_noise_samples):
            with torch.no_grad():
                if self.negative_noise_std > 0.0:
                    noise = torch.randn_like(direction) * self.negative_noise_std
                else:
                    noise = torch.zeros_like(direction)
                if dim_mask is not None and dim_mask.any():
                    noise = noise * dim_mask.to(dtype=z.dtype, device=z.device).view(1, 1, -1)
                elif dim_scale is not None:
                    noise = noise * dim_scale.to(dtype=z.dtype, device=z.device).view(1, 1, -1)
                delta = self.projected_negative_alpha * direction + noise
                delta_norm = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1.0e-12)
                max_norm = target_radius.unsqueeze(-1)
                delta = delta * torch.minimum(torch.ones_like(delta_norm), max_norm / delta_norm)
                projected_norm = torch.linalg.norm(delta, dim=-1)
                candidate = F.normalize(target + delta, dim=-1)

                candidate_dist = torch.linalg.norm(anchor - candidate, dim=-1)
                candidate_to_points = torch.linalg.norm(
                    candidate.unsqueeze(2) - z_base.view(1, 1, z_base.size(0), z_base.size(1)),
                    dim=-1,
                )
                target_labels = labels.view(1, -1, 1)
                point_labels = labels.view(1, 1, -1)
                same_points = target_labels == point_labels
                other_points = target_labels != point_labels
                same_inf = torch.full_like(candidate_to_points, float("inf"))
                other_inf = torch.full_like(candidate_to_points, float("inf"))
                d_same = torch.where(same_points, candidate_to_points, same_inf).min(dim=-1).values
                d_other = torch.where(other_points, candidate_to_points, other_inf).min(dim=-1).values
                semantic = d_same + self.projected_negative_semantic_margin < d_other
                keep = (
                    source_mask
                    & (candidate_dist < base_dist)
                    & (projected_norm <= target_radius + 1.0e-6)
                    & semantic
                )
                kept_weights = weights * keep.float()
                denom = kept_weights.sum()

            if denom.detach().item() <= 1.0e-12:
                continue
            candidate_live = F.normalize(z[None, :, :] + delta.detach(), dim=-1)
            cosine = (z[:, None, :] * candidate_live).sum(dim=-1)
            margin_violation = F.relu(cosine - self.hard_margin).pow(2)
            total = total + (kept_weights * margin_violation).sum() / (denom + 1.0e-12)
            accepted_weight += float(denom.detach().cpu())
            accepted_count += float(keep.sum().detach().cpu())

        loss = total / float(self.negative_noise_samples)
        metrics[metric_prefix] = float(loss.detach().cpu())
        metrics[f"{metric_prefix}_pairs"] = accepted_weight / float(self.negative_noise_samples)
        if candidate_count > 0.0:
            metrics[f"{metric_prefix}_accept_rate"] = accepted_count / candidate_count
        return loss, metrics

    def _balanced_hard_mixup_loss(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        neg_mask: torch.Tensor,
        pair_weights: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        metrics = {
            "balanced_hard_mixup": 0.0,
            "balanced_hard_mixup_pairs": 0.0,
            "balanced_hard_mixup_classes": 0.0,
        }
        weights = pair_weights.float().clamp(min=0.0) * neg_mask.float()
        weights = weights.masked_fill(torch.eye(z.size(0), dtype=torch.bool, device=z.device), 0.0)
        if weights.detach().sum().item() <= 1.0e-12 or self.balanced_mixup_alpha <= 0.0:
            return zero, metrics

        labels = y.view(-1).long()
        classes = torch.unique(labels)
        anchor = z[:, None, :]
        selected_targets: list[torch.Tensor] = []
        selected_weights: list[torch.Tensor] = []
        active_classes = 0
        for label in classes:
            class_mask = labels == label
            eligible = neg_mask & class_mask.view(1, -1)
            eligible_weights = weights.masked_fill(~eligible, -1.0)
            best_weight, best_idx = eligible_weights.max(dim=1)
            active = best_weight > 1.0e-12
            if not active.any():
                continue
            target = z[best_idx]
            mixed = (1.0 - self.balanced_mixup_alpha) * z + self.balanced_mixup_alpha * target
            if self.balanced_mixup_noise_std > 0.0:
                mixed = mixed + torch.randn_like(mixed) * self.balanced_mixup_noise_std
            selected_targets.append(F.normalize(mixed, dim=-1))
            selected_weights.append(active.to(dtype=z.dtype))
            active_classes += 1

        if not selected_targets:
            return zero, metrics
        candidates = torch.stack(selected_targets, dim=1)
        candidate_weights = torch.stack(selected_weights, dim=1)
        cosine = (anchor * candidates).sum(dim=-1)
        margin_violation = F.relu(cosine - self.hard_margin).pow(2)
        loss = (candidate_weights * margin_violation).sum() / (candidate_weights.sum() + 1.0e-12)
        metrics["balanced_hard_mixup"] = float(loss.detach().cpu())
        metrics["balanced_hard_mixup_pairs"] = float(candidate_weights.sum().detach().cpu())
        metrics["balanced_hard_mixup_classes"] = float(active_classes)
        return loss, metrics

    def _prototype_margin_loss(self, z: torch.Tensor, y: torch.Tensor, zero: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        metrics = {
            "prototype_margin": 0.0,
            "prototype_margin_pairs": 0.0,
        }
        labels = y.view(-1).long()
        classes = torch.unique(labels)
        if int(classes.numel()) < 2:
            return zero, metrics
        prototypes = []
        for label in classes:
            class_z = z[labels == label]
            if class_z.numel() == 0:
                continue
            prototypes.append(F.normalize(class_z.mean(dim=0), dim=0))
        if len(prototypes) < 2:
            return zero, metrics
        proto = torch.stack(prototypes, dim=0)
        valid = ~torch.eye(proto.size(0), dtype=torch.bool, device=z.device)
        cosine = proto @ proto.t()
        margin_violation = F.relu(cosine - self.hard_margin).pow(2)
        loss = margin_violation[valid].mean()
        metrics["prototype_margin"] = float(loss.detach().cpu())
        metrics["prototype_margin_pairs"] = float(valid.sum().detach().cpu())
        return loss, metrics

    def _compact_prototype_margin_loss(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        metrics = {
            "compact_prototype_margin": 0.0,
            "compact_prototype_compactness": 0.0,
            "compact_prototype_pairs": 0.0,
        }
        labels = y.view(-1).long()
        classes = torch.unique(labels)
        if int(classes.numel()) < 2:
            return zero, metrics

        prototypes = []
        target = torch.empty_like(labels)
        for idx, label in enumerate(classes):
            class_mask = labels == label
            class_z = z[class_mask]
            if class_z.numel() == 0:
                continue
            prototypes.append(F.normalize(class_z.mean(dim=0), dim=0))
            target[class_mask] = idx
        if len(prototypes) < 2:
            return zero, metrics

        proto = torch.stack(prototypes, dim=0)
        own_proto = proto[target]
        compactness = (1.0 - (z * own_proto).sum(dim=-1)).mean()

        valid = ~torch.eye(proto.size(0), dtype=torch.bool, device=z.device)
        cosine = proto @ proto.t()
        margin_violation = F.relu(cosine - self.hard_margin).pow(2)
        separation = margin_violation[valid].mean()
        loss = self.reliable_uniformity_weight * compactness + self.reliable_prototype_weight * separation
        metrics["compact_prototype_margin"] = float(loss.detach().cpu())
        metrics["compact_prototype_compactness"] = float(compactness.detach().cpu())
        metrics["compact_prototype_pairs"] = float(valid.sum().detach().cpu())
        return loss, metrics

    def _prototype_nce_loss(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        zero: torch.Tensor,
        *,
        balanced: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        metric_name = "balanced_prototype_nce" if balanced else "prototype_nce"
        metrics = {
            metric_name: 0.0,
            f"{metric_name}_classes": 0.0,
        }
        labels = y.view(-1).long()
        classes = torch.unique(labels)
        if int(classes.numel()) < 2:
            return zero, metrics
        prototypes = []
        target = torch.empty_like(labels)
        for idx, label in enumerate(classes):
            class_mask = labels == label
            class_z = z[class_mask]
            if class_z.numel() == 0:
                continue
            prototypes.append(F.normalize(class_z.mean(dim=0), dim=0))
            target[class_mask] = idx
        if len(prototypes) < 2:
            return zero, metrics
        proto = torch.stack(prototypes, dim=0)
        logits = z @ proto.t() / self.tau
        weight = None
        if balanced:
            counts = torch.stack([(labels == label).sum() for label in classes]).to(dtype=z.dtype, device=z.device)
            weight = counts.sum() / counts.clamp_min(1.0)
            weight = weight / weight.mean().clamp_min(1.0e-12)
        loss = F.cross_entropy(logits, target, weight=weight)
        metrics[metric_name] = float(loss.detach().cpu())
        metrics[f"{metric_name}_classes"] = float(len(prototypes))
        return loss, metrics

    def _negative_uniformity_loss(
        self,
        z: torch.Tensor,
        neg_mask: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        metrics = {
            "negative_uniformity": 0.0,
            "negative_uniformity_pairs": 0.0,
        }
        if not neg_mask.any():
            return zero, metrics
        cosine = z @ z.t()
        values = cosine[neg_mask]
        if values.numel() == 0:
            return zero, metrics
        loss = torch.logsumexp(values / self.tau, dim=0) - math.log(float(values.numel()))
        metrics["negative_uniformity"] = float(loss.detach().cpu())
        metrics["negative_uniformity_pairs"] = float(values.numel())
        return loss, metrics

    def _supervised_supcon_loss(
        self,
        z: torch.Tensor,
        pos_mask: torch.Tensor,
        valid: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        metrics = {
            "supervised_supcon": 0.0,
            "supervised_supcon_anchors": 0.0,
        }
        pos_count = pos_mask.float().sum(dim=1)
        usable = pos_count > 1.0e-12
        if not usable.any():
            return zero, metrics
        cosine = z @ z.t()
        logits = (cosine / self.tau).masked_fill(~valid, -1.0e9)
        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        per_anchor = -(pos_mask.float() * log_prob).sum(dim=1) / pos_count.clamp_min(1.0e-12)
        loss = per_anchor[usable].mean()
        metrics["supervised_supcon"] = float(loss.detach().cpu())
        metrics["supervised_supcon_anchors"] = float(usable.detach().sum().cpu())
        return loss, metrics

    def _weighted_negative_uniformity_loss(
        self,
        z: torch.Tensor,
        neg_mask: torch.Tensor,
        reliability_weights: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        metrics = {
            "reliable_negative_uniformity": 0.0,
            "reliable_negative_uniformity_pairs": 0.0,
            "reliable_negative_weight_mean": 0.0,
        }
        weights = reliability_weights.to(dtype=z.dtype).clamp(min=0.0) * neg_mask.float()
        weights = weights.masked_fill(torch.eye(z.size(0), dtype=torch.bool, device=z.device), 0.0)
        active = weights > 1.0e-12
        if not active.any():
            return zero, metrics
        cosine = z @ z.t()
        values = cosine[active]
        active_weights = weights[active]
        logits = values / self.tau + torch.log(active_weights.clamp_min(1.0e-12))
        loss = torch.logsumexp(logits, dim=0) - torch.log(active_weights.sum().clamp_min(1.0e-12))
        metrics["reliable_negative_uniformity"] = float(loss.detach().cpu())
        metrics["reliable_negative_uniformity_pairs"] = float(active_weights.detach().sum().cpu())
        metrics["reliable_negative_weight_mean"] = float(active_weights.detach().mean().cpu())
        return loss, metrics

    def _debiased_negative_uniformity_loss(
        self,
        z: torch.Tensor,
        neg_mask: torch.Tensor,
        false_negative_scores: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        metrics = {
            "debiased_negative_uniformity": 0.0,
            "debiased_negative_uniformity_pairs": 0.0,
            "debiased_negative_weight_mean": 0.0,
        }
        weights = (1.0 - false_negative_scores.detach()).clamp(min=self.reliable_negative_floor)
        if self.reliable_negative_power != 1.0:
            weights = weights.pow(self.reliable_negative_power)
        weights = weights.to(dtype=z.dtype) * neg_mask.float()
        weights = weights.masked_fill(torch.eye(z.size(0), dtype=torch.bool, device=z.device), 0.0)
        active = weights > 1.0e-12
        if not active.any():
            return zero, metrics
        cosine = z @ z.t()
        active_weights = weights[active]
        logits = cosine[active] / self.tau + torch.log(active_weights.clamp_min(1.0e-12))
        loss = torch.logsumexp(logits, dim=0) - torch.log(active_weights.sum().clamp_min(1.0e-12))
        metrics["debiased_negative_uniformity"] = float(loss.detach().cpu())
        metrics["debiased_negative_uniformity_pairs"] = float(active_weights.detach().sum().cpu())
        metrics["debiased_negative_weight_mean"] = float(active_weights.detach().mean().cpu())
        return loss, metrics

    def _prototype_reliability_weights(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        neg_mask: torch.Tensor,
    ) -> torch.Tensor:
        labels = y.view(-1).long()
        classes = torch.unique(labels)
        if int(classes.numel()) < 2:
            return neg_mask.float()
        prototypes = []
        target = torch.empty_like(labels)
        for idx, label in enumerate(classes):
            class_mask = labels == label
            prototypes.append(F.normalize(z[class_mask].mean(dim=0), dim=0))
            target[class_mask] = idx
        proto = torch.stack(prototypes, dim=0)
        proto_sim = z @ proto.t()
        own_sim = proto_sim.gather(1, target.view(-1, 1)).squeeze(1)
        anchor_to_target_class = proto_sim[:, target]
        target_to_anchor_class = anchor_to_target_class.t()
        target_own_margin = own_sim.view(1, -1) - target_to_anchor_class
        anchor_own_margin = own_sim.view(-1, 1) - anchor_to_target_class
        reliability = torch.sigmoid((target_own_margin + anchor_own_margin) / (2.0 * self.reliable_prototype_temperature))
        if self.reliable_negative_power != 1.0:
            reliability = reliability.pow(self.reliable_negative_power)
        reliability = reliability.clamp(min=self.reliable_negative_floor)
        reliability = reliability.masked_fill(~neg_mask, 0.0)
        reliability = reliability.masked_fill(torch.eye(z.size(0), dtype=torch.bool, device=z.device), 0.0)
        return reliability.detach()

    def _prototype_reliable_uniformity_loss(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        neg_mask: torch.Tensor,
        base_reliability: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        proto_reliability = self._prototype_reliability_weights(z, y, neg_mask)
        reliability = torch.maximum(base_reliability.detach(), proto_reliability)
        loss, uniform_metrics = self._weighted_negative_uniformity_loss(z, neg_mask, reliability, zero)
        metrics = {
            "prototype_reliable_uniformity": float(loss.detach().cpu()),
            "prototype_reliable_uniformity_pairs": uniform_metrics["reliable_negative_uniformity_pairs"],
            "prototype_reliable_weight_mean": uniform_metrics["reliable_negative_weight_mean"],
        }
        return loss, metrics

    def _safe_negative_uniformity_loss(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        neg_mask: torch.Tensor,
        base_reliability: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        proto_reliability = self._prototype_reliability_weights(z, y, neg_mask)
        reliability = base_reliability.detach().clamp(min=0.0) * proto_reliability
        loss, uniform_metrics = self._weighted_negative_uniformity_loss(z, neg_mask, reliability, zero)
        metrics = {
            "safe_negative_uniformity": float(loss.detach().cpu()),
            "safe_negative_uniformity_pairs": uniform_metrics["reliable_negative_uniformity_pairs"],
            "safe_negative_weight_mean": uniform_metrics["reliable_negative_weight_mean"],
        }
        return loss, metrics

    def _ranked_negative_margin_loss(
        self,
        z: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
        reliability_weights: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        metrics = {
            "ranked_negative_margin": 0.0,
            "ranked_negative_margin_pairs": 0.0,
        }
        weights = reliability_weights.to(dtype=z.dtype).clamp(min=0.0) * neg_mask.float()
        weights = weights.masked_fill(torch.eye(z.size(0), dtype=torch.bool, device=z.device), 0.0)
        active = weights > 1.0e-12
        if not active.any() or not pos_mask.any():
            return zero, metrics

        cosine = z @ z.t()
        pos_weights = pos_mask.float()
        pos_count = pos_weights.sum(dim=1)
        usable = pos_count > 1.0e-12
        if not usable.any():
            return zero, metrics
        pos_center = (cosine * pos_weights).sum(dim=1) / pos_count.clamp_min(1.0e-12)
        boundary = (pos_center - self.hard_margin).view(-1, 1)
        violation = F.relu(cosine - boundary).pow(2)
        row_mask = usable.view(-1, 1)
        weights = weights * row_mask.float()
        denom = weights.sum()
        if denom.detach().item() <= 1.0e-12:
            return zero, metrics
        loss = (weights * violation).sum() / (denom + 1.0e-12)
        metrics["ranked_negative_margin"] = float(loss.detach().cpu())
        metrics["ranked_negative_margin_pairs"] = float(denom.detach().cpu())
        return loss, metrics

    def _gated_ranked_negative_margin_loss(
        self,
        z: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
        reliability_weights: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        metrics = {
            "gated_ranked_negative_margin": 0.0,
            "gated_ranked_negative_margin_anchors": 0.0,
            "gated_ranked_negative_gate_mean": 0.0,
        }
        weights = reliability_weights.to(dtype=z.dtype).clamp(min=0.0) * neg_mask.float()
        weights = weights.masked_fill(torch.eye(z.size(0), dtype=torch.bool, device=z.device), 0.0)
        if not pos_mask.any() or weights.detach().sum().item() <= 1.0e-12:
            return zero, metrics

        cosine = z @ z.t()
        pos_weights = pos_mask.float()
        pos_count = pos_weights.sum(dim=1)
        row_weight = weights.sum(dim=1)
        usable = (pos_count > 1.0e-12) & (row_weight > 1.0e-12)
        if not usable.any():
            return zero, metrics

        pos_center = (cosine * pos_weights).sum(dim=1) / pos_count.clamp_min(1.0e-12)
        neg_center = (cosine * weights).sum(dim=1) / row_weight.clamp_min(1.0e-12)
        gate = torch.sigmoid((pos_center - neg_center) / self.anchor_gate_temperature).detach()

        boundary = (pos_center - self.hard_margin).view(-1, 1)
        violation = F.relu(cosine - boundary).pow(2)
        per_anchor = (weights * violation).sum(dim=1) / row_weight.clamp_min(1.0e-12)
        if self.negative_anchor_budget > 0.0:
            per_anchor = torch.minimum(per_anchor, torch.full_like(per_anchor, self.negative_anchor_budget))
        gated = gate * per_anchor
        loss = gated[usable].mean()
        metrics["gated_ranked_negative_margin"] = float(loss.detach().cpu())
        metrics["gated_ranked_negative_margin_anchors"] = float(usable.detach().sum().cpu())
        metrics["gated_ranked_negative_gate_mean"] = float(gate[usable].detach().mean().cpu())
        return loss, metrics

    def _mochi_hard_mixup_loss(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        neg_mask: torch.Tensor,
        pair_weights: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        metrics = {
            "mochi_hard_mixup": 0.0,
            "mochi_hard_mixup_pairs": 0.0,
        }
        weights = pair_weights.float().clamp(min=0.0) * self._prototype_reliability_weights(z, y, neg_mask)
        weights = weights.masked_fill(torch.eye(z.size(0), dtype=torch.bool, device=z.device), 0.0)
        if weights.detach().sum().item() <= 1.0e-12:
            return zero, metrics

        k = min(max(2, int(self.negative_noise_samples) + 1), max(2, z.size(0) - 1))
        values, indices = torch.topk(weights, k=k, dim=1)
        active = values[:, 1] > 1.0e-12
        if not active.any():
            return zero, metrics
        first = z[indices[:, 0]]
        second = z[indices[:, 1]]
        alpha = self.balanced_mixup_alpha
        mixed = F.normalize((1.0 - alpha) * first + alpha * second, dim=-1)
        cosine = (z * mixed).sum(dim=-1)
        margin_violation = F.relu(cosine - self.hard_margin).pow(2)
        row_weight = values[:, 0] + values[:, 1]
        loss = (row_weight[active] * margin_violation[active]).sum() / (row_weight[active].sum() + 1.0e-12)
        metrics["mochi_hard_mixup"] = float(loss.detach().cpu())
        metrics["mochi_hard_mixup_pairs"] = float(active.detach().sum().cpu())
        return loss, metrics

    def _reliable_negative_separation_loss(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        neg_mask: torch.Tensor,
        reliability_weights: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        proto_loss, proto_metrics = self._prototype_margin_loss(z, y, zero)
        uniform_loss, uniform_metrics = self._weighted_negative_uniformity_loss(z, neg_mask, reliability_weights, zero)
        loss = self.reliable_prototype_weight * proto_loss + self.reliable_uniformity_weight * uniform_loss
        metrics = {
            "reliable_negative_separation": float(loss.detach().cpu()),
            "reliable_negative_separation_pairs": uniform_metrics["reliable_negative_uniformity_pairs"],
        }
        metrics.update(proto_metrics)
        metrics.update(uniform_metrics)
        return loss, metrics

    def _projected_hard_noise_loss(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        neg_mask: torch.Tensor,
        hard_pair_weights: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        return self._projected_filtered_noise_loss(
            z,
            y,
            neg_mask,
            hard_pair_weights,
            zero,
            metric_prefix="projected_hard_noise",
        )

    def _augmented_negative_losses(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        valid: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
        hard_weights: torch.Tensor,
        reliability_weights: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        total = zero
        metrics = {
            "random_noise": 0.0,
            "random_noise_pairs": 0.0,
            "hard_noise": 0.0,
            "hard_noise_pairs": 0.0,
            "dimdrop_noise": 0.0,
            "dimdrop_noise_pairs": 0.0,
            "dimdrop_dims": 0.0,
            "projected_hard_noise": 0.0,
            "projected_hard_noise_pairs": 0.0,
            "projected_hard_noise_accept_rate": 0.0,
            "filtered_random_noise": 0.0,
            "filtered_random_noise_pairs": 0.0,
            "filtered_random_noise_accept_rate": 0.0,
            "dimdrop_projected_noise": 0.0,
            "dimdrop_projected_noise_pairs": 0.0,
            "dimdrop_projected_noise_accept_rate": 0.0,
            "dimdrop_projected_dims": 0.0,
            "adaptive_dim_projected_noise": 0.0,
            "adaptive_dim_projected_noise_pairs": 0.0,
            "adaptive_dim_projected_noise_accept_rate": 0.0,
            "adaptive_dim_projected_dims": 0.0,
            "balanced_hard_mixup": 0.0,
            "balanced_hard_mixup_pairs": 0.0,
            "balanced_hard_mixup_classes": 0.0,
            "prototype_margin": 0.0,
            "prototype_margin_pairs": 0.0,
            "compact_prototype_margin": 0.0,
            "compact_prototype_compactness": 0.0,
            "compact_prototype_pairs": 0.0,
            "prototype_nce": 0.0,
            "prototype_nce_classes": 0.0,
            "balanced_prototype_nce": 0.0,
            "balanced_prototype_nce_classes": 0.0,
            "negative_uniformity": 0.0,
            "negative_uniformity_pairs": 0.0,
            "supervised_supcon": 0.0,
            "supervised_supcon_anchors": 0.0,
            "reliable_negative_separation": 0.0,
            "reliable_negative_separation_pairs": 0.0,
            "reliable_negative_uniformity": 0.0,
            "reliable_negative_uniformity_pairs": 0.0,
            "reliable_negative_weight_mean": 0.0,
            "debiased_negative_uniformity": 0.0,
            "debiased_negative_uniformity_pairs": 0.0,
            "debiased_negative_weight_mean": 0.0,
            "prototype_reliable_uniformity": 0.0,
            "prototype_reliable_uniformity_pairs": 0.0,
            "prototype_reliable_weight_mean": 0.0,
            "safe_negative_uniformity": 0.0,
            "safe_negative_uniformity_pairs": 0.0,
            "safe_negative_weight_mean": 0.0,
            "ranked_negative_margin": 0.0,
            "ranked_negative_margin_pairs": 0.0,
            "gated_ranked_negative_margin": 0.0,
            "gated_ranked_negative_margin_anchors": 0.0,
            "gated_ranked_negative_gate_mean": 0.0,
            "mochi_hard_mixup": 0.0,
            "mochi_hard_mixup_pairs": 0.0,
        }
        if "random_noise" in self.negative_schemes and self.random_negative_weight > 0.0:
            loss, count = self._noise_margin_loss(z, neg_mask.float(), zero)
            total = total + self.random_negative_weight * loss
            metrics["random_noise"] = float(loss.detach().cpu())
            metrics["random_noise_pairs"] = count

        hard_pair_weights = hard_weights.detach().clamp(min=0.0) * neg_mask.float()
        if "filtered_random_noise" in self.negative_schemes and self.random_negative_weight > 0.0:
            loss, filtered_metrics = self._projected_filtered_noise_loss(
                z,
                y,
                neg_mask,
                neg_mask.float(),
                zero,
                metric_prefix="filtered_random_noise",
            )
            total = total + self.random_negative_weight * loss
            metrics.update(filtered_metrics)

        if "hard_noise" in self.negative_schemes and self.hard_negative_noise_weight > 0.0:
            loss, count = self._noise_margin_loss(z, hard_pair_weights, zero)
            total = total + self.hard_negative_noise_weight * loss
            metrics["hard_noise"] = float(loss.detach().cpu())
            metrics["hard_noise_pairs"] = count

        if "projected_hard_noise" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, projected_metrics = self._projected_hard_noise_loss(z, y, neg_mask, hard_pair_weights, zero)
            total = total + self.projected_negative_weight * loss
            metrics.update(projected_metrics)

        if "balanced_hard_mixup" in self.negative_schemes and self.projected_negative_weight > 0.0:
            weights = hard_pair_weights
            if weights.detach().sum().item() <= 1.0e-12:
                weights = neg_mask.float()
            loss, mixup_metrics = self._balanced_hard_mixup_loss(z, y, neg_mask, weights, zero)
            total = total + self.projected_negative_weight * loss
            metrics.update(mixup_metrics)

        if "prototype_margin" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, proto_metrics = self._prototype_margin_loss(z, y, zero)
            total = total + self.projected_negative_weight * loss
            metrics.update(proto_metrics)

        if "compact_prototype_margin" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, compact_proto_metrics = self._compact_prototype_margin_loss(z, y, zero)
            total = total + self.projected_negative_weight * loss
            metrics.update(compact_proto_metrics)

        if "prototype_nce" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, proto_nce_metrics = self._prototype_nce_loss(z, y, zero)
            total = total + self.projected_negative_weight * loss
            metrics.update(proto_nce_metrics)

        if "balanced_prototype_nce" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, balanced_proto_nce_metrics = self._prototype_nce_loss(z, y, zero, balanced=True)
            total = total + self.projected_negative_weight * loss
            metrics.update(balanced_proto_nce_metrics)

        if "negative_uniformity" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, uniform_metrics = self._negative_uniformity_loss(z, neg_mask, zero)
            total = total + self.projected_negative_weight * loss
            metrics.update(uniform_metrics)

        if "supervised_supcon" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, supcon_metrics = self._supervised_supcon_loss(z, pos_mask, valid, zero)
            total = total + self.projected_negative_weight * loss
            metrics.update(supcon_metrics)

        if "reliable_negative_separation" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, reliable_metrics = self._reliable_negative_separation_loss(z, y, neg_mask, reliability_weights, zero)
            total = total + self.projected_negative_weight * loss
            metrics.update(reliable_metrics)

        if "debiased_negative_uniformity" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, debiased_metrics = self._debiased_negative_uniformity_loss(z, neg_mask, 1.0 - reliability_weights, zero)
            total = total + self.projected_negative_weight * loss
            metrics.update(debiased_metrics)

        if "prototype_reliable_uniformity" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, proto_reliable_metrics = self._prototype_reliable_uniformity_loss(
                z,
                y,
                neg_mask,
                reliability_weights,
                zero,
            )
            total = total + self.projected_negative_weight * loss
            metrics.update(proto_reliable_metrics)

        if "safe_negative_uniformity" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, safe_metrics = self._safe_negative_uniformity_loss(z, y, neg_mask, reliability_weights, zero)
            total = total + self.projected_negative_weight * loss
            metrics.update(safe_metrics)

        if "ranked_negative_margin" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, ranked_metrics = self._ranked_negative_margin_loss(
                z,
                pos_mask,
                neg_mask,
                reliability_weights,
                zero,
            )
            total = total + self.projected_negative_weight * loss
            metrics.update(ranked_metrics)

        if "gated_ranked_negative_margin" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, gated_metrics = self._gated_ranked_negative_margin_loss(
                z,
                pos_mask,
                neg_mask,
                reliability_weights,
                zero,
            )
            total = total + self.projected_negative_weight * loss
            metrics.update(gated_metrics)

        if "mochi_hard_mixup" in self.negative_schemes and self.projected_negative_weight > 0.0:
            weights = torch.maximum(hard_pair_weights, reliability_weights.detach() * neg_mask.float())
            loss, mochi_metrics = self._mochi_hard_mixup_loss(z, y, neg_mask, weights, zero)
            total = total + self.projected_negative_weight * loss
            metrics.update(mochi_metrics)

        if "dimdrop_noise" in self.negative_schemes and self.dimdrop_negative_weight > 0.0:
            dim_mask = self._dimension_drop_mask(z, valid, pos_mask, zero)
            weights = hard_pair_weights
            if weights.detach().sum().item() <= 1.0e-12:
                weights = neg_mask.float()
            loss, count = self._noise_margin_loss(z, weights, zero, dim_mask=dim_mask)
            total = total + self.dimdrop_negative_weight * loss
            metrics["dimdrop_noise"] = float(loss.detach().cpu())
            metrics["dimdrop_noise_pairs"] = count
            metrics["dimdrop_dims"] = float(dim_mask.detach().sum().cpu())

        if "dimdrop_projected_noise" in self.negative_schemes and self.dimdrop_negative_weight > 0.0:
            dim_mask = self._dimension_drop_mask(z, valid, pos_mask, zero)
            weights = hard_pair_weights
            if weights.detach().sum().item() <= 1.0e-12:
                weights = neg_mask.float()
            loss, dim_projected_metrics = self._projected_filtered_noise_loss(
                z,
                y,
                neg_mask,
                weights,
                zero,
                metric_prefix="dimdrop_projected_noise",
                dim_mask=dim_mask,
            )
            total = total + self.dimdrop_negative_weight * loss
            metrics.update(dim_projected_metrics)
            metrics["dimdrop_projected_dims"] = float(dim_mask.detach().sum().cpu())

        if "adaptive_dim_projected_noise" in self.negative_schemes and self.dimdrop_negative_weight > 0.0:
            dim_scale, important_mask = self._adaptive_dimension_scale(z, y, valid, pos_mask, zero)
            weights = hard_pair_weights
            if weights.detach().sum().item() <= 1.0e-12:
                weights = neg_mask.float()
            loss, adaptive_metrics = self._projected_filtered_noise_loss(
                z,
                y,
                neg_mask,
                weights,
                zero,
                metric_prefix="adaptive_dim_projected_noise",
                dim_scale=dim_scale,
            )
            total = total + self.dimdrop_negative_weight * loss
            metrics.update(adaptive_metrics)
            metrics["adaptive_dim_projected_dims"] = float(important_mask.detach().sum().cpu())
        return total, metrics

    def _forward_learned(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        ids: torch.Tensor,
        valid: torch.Tensor,
        same: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
        base_logits: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        assert self.affinity_mlp is not None
        pair_features = self.pair_features[ids][:, ids]
        pair_logits = self.affinity_mlp(pair_features).squeeze(-1)
        pair_affinity = torch.sigmoid(pair_logits).masked_fill(~valid, 0.0)

        log_prob = base_logits - torch.logsumexp(base_logits, dim=1, keepdim=True)
        pos_scores = pair_affinity * pos_mask.float()
        pos_norm = pos_scores.sum(dim=1, keepdim=True)
        usable = pos_norm.squeeze(1) > 1.0e-12
        if usable.any():
            q = pos_scores / (pos_norm + 1.0e-12)
            per_anchor = -(q * log_prob).sum(dim=1)
            contrastive = per_anchor[usable].mean()
        else:
            contrastive = zero

        target = same.float()
        valid_logits = pair_logits[valid]
        valid_targets = target[valid]
        if valid_logits.numel() > 0:
            positives = valid_targets.sum()
            negatives = valid_targets.numel() - positives
            pos_weight = (negatives / (positives + 1.0e-12)).clamp(min=1.0)
            affinity_supervision = F.binary_cross_entropy_with_logits(
                valid_logits,
                valid_targets,
                pos_weight=pos_weight,
            )
        else:
            affinity_supervision = zero

        hard_pair_weight = F.relu((pair_affinity - 0.5) / 0.5) * neg_mask.float()
        if "ambiguous_hard_filter" in self.negative_schemes and self.ambiguous_negative_suppression > 0.0:
            hard_pair_weight = hard_pair_weight * (1.0 - self.ambiguous_negative_suppression * pair_affinity.detach())
        hard_pair_mask = neg_mask & (hard_pair_weight > 1.0e-12)
        if hard_pair_mask.any():
            cosine = z @ z.t()
            margin_violation = F.relu(cosine - self.hard_margin).pow(2)
            hard_margin = (hard_pair_weight[hard_pair_mask] * margin_violation[hard_pair_mask]).sum()
            hard_margin = hard_margin / (hard_pair_weight[hard_pair_mask].sum() + 1.0e-12)
            hard_pair_count = float(hard_pair_mask.sum().detach().cpu())
        else:
            hard_margin = zero
            hard_pair_count = 0.0

        augmented, aug_metrics = self._augmented_negative_losses(
            z,
            y,
            valid,
            pos_mask,
            neg_mask,
            pair_affinity.detach() * neg_mask.float(),
            (1.0 - pair_affinity.detach()).clamp(min=self.reliable_negative_floor).pow(self.reliable_negative_power),
            zero,
        )
        total = (
            contrastive
            + self.hard_margin_weight * hard_margin
            + self.affinity_supervision_weight * affinity_supervision
            + augmented
        )
        metrics = {
            "contrastive": float(contrastive.detach().cpu()),
            "hard_margin": float(hard_margin.detach().cpu()),
            "hard_pairs": hard_pair_count,
            "affinity_supervision": float(affinity_supervision.detach().cpu()),
            "affinity_mean": float(pair_affinity[valid].mean().detach().cpu()) if valid.any() else 0.0,
        }
        metrics.update(aug_metrics)
        return total, metrics

    @torch.no_grad()
    def full_affinity(self, chunk_size: int = 256) -> torch.Tensor | None:
        if self.affinity_mode != "learned" or self.affinity_mlp is None:
            return None
        features = self.pair_features
        chunks = []
        was_training = self.affinity_mlp.training
        self.affinity_mlp.eval()
        for start in range(0, features.size(0), chunk_size):
            logits = self.affinity_mlp(features[start : start + chunk_size]).squeeze(-1)
            chunks.append(torch.sigmoid(logits))
        if was_training:
            self.affinity_mlp.train()
        affinity = torch.cat(chunks, dim=0)
        affinity.fill_diagonal_(1.0)
        return affinity

    def forward(self, z: torch.Tensor, y: torch.Tensor, matrix_id: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        batch_size = z.size(0)
        zero = z.sum() * 0.0
        if batch_size < 2:
            return zero, {
                "contrastive": 0.0,
                "hard_margin": 0.0,
                "hard_pairs": 0.0,
                "affinity_supervision": 0.0,
                "affinity_mean": 0.0,
            }

        ids = matrix_id.view(-1).long()
        y = y.view(-1).long()
        eye = torch.eye(batch_size, dtype=torch.bool, device=z.device)
        valid = ~eye
        same = y[:, None] == y[None, :]
        pos_mask = same & valid
        neg_mask = (~same) & valid

        batch_kernels = self.kernels[:, ids][:, :, ids]
        if self.kernel_pair_masks is not None:
            batch_kernel_masks = self.kernel_pair_masks[:, ids][:, :, ids]
        else:
            batch_kernel_masks = None
        cosine = z @ z.t()
        base_logits = (cosine / self.tau).masked_fill(~valid, -1.0e9)

        if self.affinity_mode == "learned":
            return self._forward_learned(
                z,
                y,
                ids,
                valid,
                same,
                pos_mask,
                neg_mask,
                base_logits,
                zero,
            )

        anchor_scalers = self.class_scalers[y]
        anchor_thresholds = self.hard_thresholds[y]
        contrastive_num = zero
        contrastive_den = zero
        hard_num = zero
        hard_den = zero
        hard_pair_count = 0.0
        hard_noise_weights = torch.zeros_like(cosine)
        reliable_negative_weights = torch.zeros_like(cosine)

        for order_idx in range(batch_kernels.size(0)):
            scaler = anchor_scalers[:, order_idx].clamp(0.0, 1.0)
            if torch.max(scaler).detach().item() <= 1.0e-12:
                continue

            order_valid = valid
            if batch_kernel_masks is not None:
                order_valid = order_valid & batch_kernel_masks[order_idx]
            order_pos_mask = pos_mask & order_valid
            order_neg_mask = neg_mask & order_valid

            wl_pair = batch_kernels[order_idx].clamp(0.0, 1.0)
            order_reliability = (1.0 - wl_pair.detach()).clamp(min=self.reliable_negative_floor)
            if self.reliable_negative_power != 1.0:
                order_reliability = order_reliability.pow(self.reliable_negative_power)
            reliable_negative_weights = torch.maximum(
                reliable_negative_weights,
                order_reliability * order_neg_mask.float() * scaler.view(-1, 1),
            )
            threshold = anchor_thresholds[:, order_idx].view(-1, 1).clamp(0.0, 1.0)
            denom = torch.clamp(1.0 - threshold, min=1.0e-6)
            hard_strength = torch.zeros_like(wl_pair)
            hard_strength[order_neg_mask] = F.relu(((wl_pair - threshold) / denom)[order_neg_mask])
            hard_strength = hard_strength.clamp(max=1.0)
            if "ambiguous_hard_filter" in self.negative_schemes and self.ambiguous_negative_suppression > 0.0:
                hard_strength = hard_strength * (1.0 - self.ambiguous_negative_suppression * wl_pair.detach())

            logits = base_logits + self.hard_logit_boost * hard_strength
            log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
            pos_scores = torch.exp(wl_pair / self.wl_tau) * order_pos_mask.float()
            pos_norm = pos_scores.sum(dim=1, keepdim=True)
            usable = (pos_norm.squeeze(1) > 1.0e-12) & (scaler > 1.0e-12)
            if usable.any():
                q = pos_scores / (pos_norm + 1.0e-12)
                per_anchor = -(q * log_prob).sum(dim=1)
                contrastive_num = contrastive_num + (scaler[usable] * per_anchor[usable]).sum()
                contrastive_den = contrastive_den + scaler[usable].sum()

            hard_pair_weight = hard_strength * scaler.view(-1, 1)
            hard_noise_weights = torch.maximum(hard_noise_weights, hard_pair_weight.detach())
            hard_pair_mask = order_neg_mask & (hard_pair_weight > 1.0e-12)
            if hard_pair_mask.any():
                margin_violation = F.relu(cosine - self.hard_margin).pow(2)
                hard_num = hard_num + (hard_pair_weight[hard_pair_mask] * margin_violation[hard_pair_mask]).sum()
                hard_den = hard_den + hard_pair_weight[hard_pair_mask].sum()
                hard_pair_count += float(hard_pair_mask.sum().detach().cpu())

        contrastive = contrastive_num / (contrastive_den + 1.0e-12) if contrastive_den.detach().item() > 0 else zero
        hard_margin = hard_num / (hard_den + 1.0e-12) if hard_den.detach().item() > 0 else zero

        augmented, aug_metrics = self._augmented_negative_losses(
            z,
            y,
            valid,
            pos_mask,
            neg_mask,
            hard_noise_weights,
            reliable_negative_weights,
            zero,
        )

        total = contrastive + self.hard_margin_weight * hard_margin + augmented
        metrics = {
            "contrastive": float(contrastive.detach().cpu()),
            "hard_margin": float(hard_margin.detach().cpu()),
            "hard_pairs": hard_pair_count,
            "affinity_supervision": 0.0,
            "affinity_mean": 0.0,
        }
        metrics.update(aug_metrics)
        return total, metrics


def preprocess_data_list(
    dataset: TUDataset,
    selected: np.ndarray,
    *,
    dataset_name: str,
    model_type: str,
    degree_cap: int,
    feature_policy: str,
    node_label_mask: set[int] | None,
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

        data.x = mask_node_features(data.x, node_label_mask)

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


def pna_degree_histogram(data_list: list, train_idx: list[int]) -> torch.Tensor:
    degrees = []
    for idx in train_idx:
        data = data_list[int(idx)]
        degrees.append(degree(data.edge_index[1], num_nodes=data.num_nodes, dtype=torch.long))
    if not degrees:
        return torch.ones(1, dtype=torch.long)
    all_degrees = torch.cat(degrees, dim=0)
    return torch.bincount(all_degrees, minlength=int(all_degrees.max().item()) + 1)


def compute_class_scalers(
    kernels: list[np.ndarray],
    labels: np.ndarray,
    kernel_pair_masks: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    num_orders = len(kernels)
    num_classes = int(labels.max()) + 1
    scores = np.zeros((num_classes, num_orders), dtype=np.float64)

    for order_idx, kernel in enumerate(kernels):
        pair_mask = kernel_pair_masks[order_idx] if kernel_pair_masks is not None else None
        classes, cov = covariance_matrix(kernel, labels, pair_mask=pair_mask)
        class_to_pos = {int(label): pos for pos, label in enumerate(classes)}
        for label in range(num_classes):
            pos = class_to_pos.get(label)
            if pos is None or len(classes) <= 1:
                continue
            self_cov = float(cov[pos, pos])
            if not math.isfinite(self_cov):
                continue
            off_cov = np.delete(cov[pos], pos)
            off_cov = off_cov[np.isfinite(off_cov)]
            if off_cov.size == 0:
                continue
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
    kernel_pair_masks: list[np.ndarray] | None = None,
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
            if kernel_pair_masks is not None:
                mask_values = kernel_pair_masks[order_idx][np.ix_(anchors, diff)].reshape(-1)
                values = values[mask_values]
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
    partial_3wl_node_threshold: int,
    score_floor: float,
    hard_quantile: float,
    node_label_mask: set[int] | None,
    node_label_mask_name: str,
    wl_match_mode: str,
    soft_wl_dim: int,
    soft_wl_alpha: float,
    soft_wl_epochs: int,
    soft_wl_samples_per_graph: int,
    soft_wl_negatives: int,
    soft_wl_batch_size: int,
    soft_wl_lr: float,
    soft_wl_temperature: float,
    soft_wl_weight_decay: float,
    soft_wl_seed: int,
    soft_wl_device: torch.device,
    soft_wl_init_mode: str,
    soft_wl_save_hard_reference: bool,
    out_prefix: Path,
) -> dict:
    graphs = [build_labeled_graph(dataset[int(i)], node_label_mask=node_label_mask) for i in selected]
    stats, stat_names, stat_summaries = structural_stats(graphs)
    graph_sizes = np.asarray([graph_size(graph) for graph in graphs], dtype=np.int64)
    max_nodes = int(np.max(graph_sizes)) if graph_sizes.size else 0
    use_partial_3wl = 3 in orders and partial_3wl_node_threshold > 0
    full_3wl_sizes = graph_sizes
    if use_partial_3wl:
        full_3wl_sizes = graph_sizes[graph_sizes < int(partial_3wl_node_threshold)]
    if 3 in orders and h3 > 0 and not use_partial_3wl and max_nodes > max_3wl_nodes:
        raise RuntimeError(
            f"3-WL requested but selected max_nodes={max_nodes} exceeds --max-3wl-nodes={max_3wl_nodes}"
        )
    if 3 in orders and h3 > 0 and max_3wl_work > 0:
        sizes = full_3wl_sizes.astype(object)
        work = int((sizes ** 4).sum()) if sizes.size else 0
        if work > max_3wl_work:
            raise RuntimeError(
                f"3-WL h={h3} estimated sum(n^4)={work} exceeds --max-3wl-work={max_3wl_work}"
            )

    kernels: list[np.ndarray] = []
    raw_kernels: list[np.ndarray] = []
    kernel_pair_masks: list[np.ndarray] = []
    kernel_names: list[str] = []
    soft_wl_metadata: dict[str, dict] = {}
    hard_reference_kernels: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    analyses: dict[str, dict] = {}
    covariances: dict[str, dict] = {}
    for order in orders:
        order_start = time.time()
        print(f"{out_prefix.name}: computing {order}-WL features", flush=True)
        if order == 1:
            features = wl1_features(graphs, h1)
        elif order == 2:
            features = wl2_features(graphs, h2)
        elif order == 3:
            if use_partial_3wl:
                eligible_local = np.where(graph_sizes < int(partial_3wl_node_threshold))[0].astype(int)
                eligible_graphs = [graphs[int(idx)] for idx in eligible_local]
                pair_mask = np.zeros((len(graphs), len(graphs)), dtype=bool)
                if eligible_local.size:
                    pair_mask[np.ix_(eligible_local, eligible_local)] = True
                features = (wl3_h0_features(eligible_graphs) if h3 == 0 else wl3_features(eligible_graphs, h3)) if eligible_graphs else []
            else:
                eligible_local = None
                pair_mask = np.ones((len(graphs), len(graphs)), dtype=bool)
                features = wl3_h0_features(graphs) if h3 == 0 else wl3_features(graphs, h3)
        else:
            raise ValueError(f"unsupported WL order: {order}")
        if order != 3:
            pair_mask = np.ones((len(graphs), len(graphs)), dtype=bool)
            eligible_local = None

        if order == 3 and use_partial_3wl and not features:
            raw_kernel = np.zeros((len(graphs), len(graphs)), dtype=np.float32)
            norm_kernel = np.zeros((len(graphs), len(graphs)), dtype=np.float32)
            soft_info = {
                "num_colors": 0,
                "partial_3wl": True,
                "eligible_graphs": 0,
                "node_threshold": int(partial_3wl_node_threshold),
                "kernel": "3-WL skipped because no selected graph satisfied the partial node threshold",
                "positive_pairs_sampled": 0,
                "seconds": 0.0,
            }
            if wl_match_mode == "soft":
                soft_wl_metadata[str(order)] = soft_info
            kernel_name = f"{'Soft ' if wl_match_mode == 'soft' else ''}3-WL(<{partial_3wl_node_threshold} nodes)"
        elif wl_match_mode == "soft":
            if soft_wl_save_hard_reference:
                hard_raw_kernel, hard_norm_kernel = kernel_from_features(features)
                if order == 3 and use_partial_3wl:
                    full_hard_raw = np.zeros((len(graphs), len(graphs)), dtype=np.float32)
                    full_hard_norm = np.zeros((len(graphs), len(graphs)), dtype=np.float32)
                    assert eligible_local is not None
                    full_hard_raw[np.ix_(eligible_local, eligible_local)] = hard_raw_kernel
                    full_hard_norm[np.ix_(eligible_local, eligible_local)] = hard_norm_kernel
                    hard_reference_kernels[order] = (full_hard_raw, full_hard_norm)
                else:
                    hard_reference_kernels[order] = (hard_raw_kernel, hard_norm_kernel)
            raw_kernel, norm_kernel, soft_info = soft_wl_kernel_from_features(
                features,
                dim=soft_wl_dim,
                alpha=soft_wl_alpha,
                epochs=soft_wl_epochs,
                samples_per_graph=soft_wl_samples_per_graph,
                negative_samples=soft_wl_negatives,
                batch_size=soft_wl_batch_size,
                lr=soft_wl_lr,
                temperature=soft_wl_temperature,
                weight_decay=soft_wl_weight_decay,
                seed=soft_wl_seed + int(order) * 1009,
                device=soft_wl_device,
                init_mode=soft_wl_init_mode,
            )
            soft_wl_metadata[str(order)] = soft_info
            if order == 3 and use_partial_3wl:
                full_raw = np.zeros((len(graphs), len(graphs)), dtype=np.float32)
                full_norm = np.zeros((len(graphs), len(graphs)), dtype=np.float32)
                assert eligible_local is not None
                full_raw[np.ix_(eligible_local, eligible_local)] = raw_kernel
                full_norm[np.ix_(eligible_local, eligible_local)] = norm_kernel
                raw_kernel = full_raw
                norm_kernel = full_norm
                soft_info["partial_3wl"] = True
                soft_info["eligible_graphs"] = int(eligible_local.size)
                soft_info["node_threshold"] = int(partial_3wl_node_threshold)
                kernel_name = f"Soft 3-WL(<{partial_3wl_node_threshold} nodes)"
            else:
                kernel_name = f"Soft {order}-WL" if order != 3 or h3 != 0 else "Soft 3-WL(h=0)"
        else:
            hard_raw_kernel, hard_norm_kernel = kernel_from_features(features)
            raw_kernel, norm_kernel = hard_raw_kernel, hard_norm_kernel
            if order == 3 and use_partial_3wl:
                full_raw = np.zeros((len(graphs), len(graphs)), dtype=np.float32)
                full_norm = np.zeros((len(graphs), len(graphs)), dtype=np.float32)
                assert eligible_local is not None
                full_raw[np.ix_(eligible_local, eligible_local)] = raw_kernel
                full_norm[np.ix_(eligible_local, eligible_local)] = norm_kernel
                raw_kernel = full_raw
                norm_kernel = full_norm
                kernel_name = f"3-WL(<{partial_3wl_node_threshold} nodes)"
            else:
                kernel_name = f"{order}-WL" if order != 3 or h3 != 0 else "3-WL(h=0)"
            hard_reference_kernels[order] = (raw_kernel, norm_kernel)
        raw_kernels.append(raw_kernel)
        kernels.append(norm_kernel)
        kernel_pair_masks.append(pair_mask)
        kernel_names.append(kernel_name)
        analyses[kernel_name] = analyze_kernel(norm_kernel, labels, kernel_name, pair_mask=pair_mask)
        classes, cov = covariance_matrix(norm_kernel, labels, pair_mask=pair_mask)
        covariances[kernel_name] = {
            "classes": classes.astype(int).tolist(),
            "matrix": cov.tolist(),
        }
        print(
            f"{out_prefix.name}: finished {kernel_name} in {time.time() - order_start:.1f}s",
            flush=True,
        )

    informative_scores, class_scalers = compute_class_scalers(kernels, labels, kernel_pair_masks=kernel_pair_masks)
    hard_thresholds = compute_hard_threshold(
        kernels,
        labels,
        class_scalers,
        quantile=hard_quantile,
        kernel_pair_masks=kernel_pair_masks,
    )
    pair_features_raw, pair_features, pair_feature_names = pair_feature_bundle(
        kernels,
        kernel_names,
        stats,
        stat_names,
    )

    npz_path = out_prefix.with_suffix(".npz")
    save_dict = {
        "ids": selected,
        "labels": labels,
        "orders": np.asarray(orders, dtype=int),
        "kernel_names": np.asarray(kernel_names),
        "informative_scores": informative_scores,
        "class_scalers": class_scalers,
        "class_weights": class_scalers,
        "hard_thresholds": hard_thresholds,
        "pair_features": pair_features,
        "pair_features_raw": pair_features_raw,
        "pair_feature_names": np.asarray(pair_feature_names),
        "kernel_pair_masks": np.stack(kernel_pair_masks, axis=0).astype(bool),
        "graph_structural_stats": stats,
        "graph_structural_stat_names": np.asarray(stat_names),
    }
    for order, raw_kernel, norm_kernel in zip(orders, raw_kernels, kernels):
        save_dict[f"K_{order}wl"] = raw_kernel
        save_dict[f"Knorm_{order}wl"] = norm_kernel
        if wl_match_mode == "soft" and order in hard_reference_kernels:
            hard_raw_kernel, hard_norm_kernel = hard_reference_kernels[order]
            save_dict[f"Khard_{order}wl"] = hard_raw_kernel
            save_dict[f"Knorm_hard_{order}wl"] = hard_norm_kernel
    np.savez_compressed(npz_path, **save_dict)

    metadata_path = out_prefix.with_suffix(".json")
    metadata = {
        "orders": orders,
        "kernel_names": kernel_names,
        "wl_match_mode": wl_match_mode,
        "soft_wl": {
            "enabled": wl_match_mode == "soft",
            "dim": soft_wl_dim,
            "alpha": soft_wl_alpha,
            "epochs": soft_wl_epochs,
            "samples_per_graph": soft_wl_samples_per_graph,
            "negative_samples": soft_wl_negatives,
            "batch_size": soft_wl_batch_size,
            "lr": soft_wl_lr,
            "temperature": soft_wl_temperature,
            "weight_decay": soft_wl_weight_decay,
            "seed": soft_wl_seed,
            "device": str(soft_wl_device),
            "init_mode": soft_wl_init_mode,
            "hard_reference_saved": bool(soft_wl_save_hard_reference),
            "orders": soft_wl_metadata,
            "kernel": "thresholded graph color-embedding dot product; orthogonal init with 0 epochs uses the hard normalized WL color-count cosine exactly",
            "training": "sampled same-graph color co-occurrence with negative sampling",
        },
        "h": {"1": h1, "2": h2, "3": h3},
        "wl_initial_colors": "discrete node labels from data.x; one-hot rows use argmax labels",
        "max_nodes": int(max_nodes),
        "estimated_3wl_work_sum_n4": estimate_3wl_work(full_3wl_sizes.astype(np.int64)),
        "partial_3wl_node_threshold": int(partial_3wl_node_threshold) if use_partial_3wl else None,
        "partial_3wl_eligible_graphs": int(full_3wl_sizes.size) if use_partial_3wl else None,
        "score_floor": score_floor,
        "hard_quantile": hard_quantile,
        "hard_thresholds": hard_thresholds.tolist(),
        "node_label_mask": sorted(int(item) for item in node_label_mask) if node_label_mask else [],
        "node_label_mask_name": node_label_mask_name,
        "label_distribution": label_distribution(labels),
        "analyses": analyses,
        "covariances": covariances,
        "pair_feature_names": pair_feature_names,
        "graph_structural_stat_names": stat_names,
        "graph_structural_stats_summary": {
            name: {
                "mean": float(np.mean(stats[:, idx])),
                "std": float(np.std(stats[:, idx])),
                "min": float(np.min(stats[:, idx])),
                "max": float(np.max(stats[:, idx])),
            }
            for idx, name in enumerate(stat_names)
        },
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
        "kernel_names": kernel_names,
        "informative_scores": informative_scores,
        "class_scalers": class_scalers,
        "class_weights": class_scalers,
        "hard_thresholds": hard_thresholds,
        "pair_features": pair_features,
        "pair_features_raw": pair_features_raw,
        "pair_feature_names": pair_feature_names,
        "kernel_pair_masks": kernel_pair_masks,
        "graph_structural_stats": stats,
        "graph_structural_stat_names": stat_names,
        "graph_structural_stats_per_graph": stat_summaries,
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
    node_label_mask: str = ""
    node_label_mask_scope: str = ""
    wl_node_label_mask: str = ""
    gin_node_label_mask: str = ""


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
    learned_affinity_matrices: list[np.ndarray] = []
    start = time.time()

    if use_contrastive:
        kernels_tensor = torch.tensor(np.stack(wl_bundle["kernels"], axis=0), dtype=torch.float, device=device)
        class_scalers_tensor = torch.tensor(wl_bundle["class_scalers"], dtype=torch.float, device=device)
        hard_thresholds_tensor = torch.tensor(wl_bundle["hard_thresholds"], dtype=torch.float, device=device)
        pair_features_tensor = torch.tensor(wl_bundle["pair_features"], dtype=torch.float, device=device)
        kernel_pair_masks = wl_bundle.get("kernel_pair_masks")
        kernel_pair_masks_tensor = (
            torch.tensor(np.stack(kernel_pair_masks, axis=0), dtype=torch.bool, device=device)
            if kernel_pair_masks is not None
            else None
        )
    else:
        kernels_tensor = None
        class_scalers_tensor = None
        hard_thresholds_tensor = None
        pair_features_tensor = None
        kernel_pair_masks_tensor = None

    if args.cv_folds > 1:
        all_splits = stratified_kfold(labels, args.cv_folds, seed=args.seed, protocol=args.cv_protocol)
        if args.cv_fold_index is not None:
            if args.cv_fold_index < 0 or args.cv_fold_index >= len(all_splits):
                raise ValueError(f"--cv-fold-index must be in [0, {len(all_splits) - 1}]")
            fold_ids = [int(args.cv_fold_index)]
            splits = [all_splits[int(args.cv_fold_index)]]
        else:
            fold_ids = list(range(len(all_splits)))
            splits = all_splits
    else:
        fold_ids = list(range(args.splits))
        splits = [
            stratified_split(
                labels,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                seed=args.seed + split,
            )
            for split in range(args.splits)
        ]

    for split_pos, (train_idx, val_idx, test_idx) in enumerate(splits):
        split = fold_ids[split_pos]
        seed_everything(args.seed + split)
        train_loader = DataLoader([data_list[i] for i in train_idx], batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader([data_list[i] for i in val_idx], batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader([data_list[i] for i in test_idx], batch_size=args.batch_size, shuffle=False)

        social_datasets = {"COLLAB", "IMDB-BINARY", "IMDB-MULTI", "REDDIT-BINARY", "REDDIT-MULTI-5K"}
        pooling = args.pooling
        if pooling == "auto":
            pooling = "mean" if dataset_name in social_datasets else "add"

        pna_deg = pna_degree_histogram(data_list, train_idx) if model_type == "pna" else None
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
            sortpool_k=args.sortpool_k,
            pna_deg=pna_deg,
            gat_heads=getattr(args, "gat_heads", 4),
        ).to(device)
        if use_contrastive:
            contrastive_loss = WLContrastiveLoss(
                kernels=kernels_tensor,
                class_scalers=class_scalers_tensor,
                hard_thresholds=hard_thresholds_tensor,
                kernel_pair_masks=kernel_pair_masks_tensor,
                pair_features=pair_features_tensor,
                affinity_mode=args.affinity_mode,
                affinity_hidden_dim=args.affinity_hidden_dim,
                affinity_dropout=args.affinity_dropout,
                affinity_supervision_weight=args.affinity_supervision_weight,
                tau=args.contrastive_tau,
                wl_tau=args.wl_tau,
                hard_logit_boost=args.hard_logit_boost,
                hard_margin=args.hard_margin,
                hard_margin_weight=args.hard_margin_weight,
                negative_schemes=getattr(args, "negative_schemes", []),
                negative_noise_std=getattr(args, "negative_noise_std", 0.05),
                negative_noise_samples=getattr(args, "negative_noise_samples", 1),
                negative_noise_max_ratio=getattr(args, "negative_noise_max_ratio", 0.5),
                random_negative_weight=getattr(args, "random_negative_weight", 0.2),
                hard_negative_noise_weight=getattr(args, "hard_negative_noise_weight", 0.2),
                dimdrop_negative_weight=getattr(args, "dimdrop_negative_weight", 0.2),
                projected_negative_weight=getattr(args, "projected_negative_weight", 0.2),
                projected_negative_alpha=getattr(args, "projected_negative_alpha", 0.05),
                projected_negative_beta=getattr(args, "projected_negative_beta", 0.25),
                projected_negative_semantic_margin=getattr(args, "projected_negative_semantic_margin", 0.0),
                dimdrop_top_frac=getattr(args, "dimdrop_top_frac", 0.25),
                dimdrop_loss_margin=getattr(args, "dimdrop_loss_margin", 0.02),
                independent_noise_multiplier=getattr(args, "independent_noise_multiplier", 3.0),
                adaptive_important_noise_multiplier=getattr(args, "adaptive_important_noise_multiplier", 2.0),
                adaptive_unimportant_noise_multiplier=getattr(args, "adaptive_unimportant_noise_multiplier", 0.25),
                balanced_mixup_alpha=getattr(args, "balanced_mixup_alpha", 0.2),
                balanced_mixup_noise_std=getattr(args, "balanced_mixup_noise_std", 0.0),
                ambiguous_negative_suppression=getattr(args, "ambiguous_negative_suppression", 0.5),
                reliable_negative_power=getattr(args, "reliable_negative_power", 1.0),
                reliable_negative_floor=getattr(args, "reliable_negative_floor", 0.05),
                reliable_prototype_weight=getattr(args, "reliable_prototype_weight", 0.5),
                reliable_uniformity_weight=getattr(args, "reliable_uniformity_weight", 1.0),
                reliable_prototype_temperature=getattr(args, "reliable_prototype_temperature", 0.2),
                anchor_gate_temperature=getattr(args, "anchor_gate_temperature", 0.1),
                negative_anchor_budget=getattr(args, "negative_anchor_budget", 0.05),
            ).to(device)
            optimizer_params = list(model.parameters()) + list(contrastive_loss.parameters())
        else:
            contrastive_loss = None
            optimizer_params = list(model.parameters())

        optimizer = torch.optim.Adam(optimizer_params, lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.lr_decay_step,
            gamma=args.lr_decay_gamma,
        )
        base_projected_negative_weight = getattr(args, "projected_negative_weight", 0.2)

        best_val = -1.0
        best_test = 0.0
        for epoch in range(1, args.epochs + 1):
            model.train()
            if use_contrastive and contrastive_loss is not None:
                warmup_epochs = max(0, int(getattr(args, "negative_weight_warmup_epochs", 0)))
                start_scale = max(0.0, float(getattr(args, "negative_weight_start_scale", 1.0)))
                if warmup_epochs > 0:
                    progress = min(1.0, float(epoch) / float(warmup_epochs))
                    scale = start_scale + (1.0 - start_scale) * progress
                else:
                    scale = 1.0
                contrastive_loss.projected_negative_weight = base_projected_negative_weight * scale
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
        if use_contrastive and contrastive_loss is not None and args.affinity_mode == "learned":
            full_affinity = contrastive_loss.full_affinity()
            if full_affinity is not None:
                learned_affinity_matrices.append(full_affinity.detach().cpu().numpy())
        print(
            f"{dataset_name}/{model_type}/"
            f"{'learned_wlcl' if use_contrastive and args.affinity_mode == 'learned' else 'wlcl' if use_contrastive else 'baseline'} "
            f"fold {split + 1}/{args.cv_folds if args.cv_folds > 1 else len(splits)}: "
            f"best_val={best_val:.4f}, test_at_best_val={best_test:.4f}",
            flush=True,
        )

    elapsed = time.time() - start
    variant = "learned_wlcl" if use_contrastive and args.affinity_mode == "learned" else "wlcl" if use_contrastive else "baseline"
    if use_contrastive and args.affinity_mode == "learned" and learned_affinity_matrices:
        affinity = np.mean(np.stack(learned_affinity_matrices, axis=0), axis=0)
        classes, affinity_cov = covariance_matrix(affinity, labels)
        affinity_path = out_dir / f"learned_affinity_{safe_name(dataset_name)}_{model_type}.npy"
        np.save(affinity_path, affinity)
        metadata_path = Path(wl_bundle["metadata"])
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        learned = metadata.setdefault("learned_affinities", {})
        valid = ~np.eye(len(labels), dtype=bool)
        same = labels[:, None] == labels[None, :]
        learned[model_type] = {
            "variant": variant,
            "folds_averaged": len(learned_affinity_matrices),
            "classes": classes.astype(int).tolist(),
            "matrix": affinity_cov.tolist(),
            "same_label_mean": float(np.mean(affinity[same & valid])) if np.any(same & valid) else math.nan,
            "different_label_mean": float(np.mean(affinity[(~same) & valid])) if np.any((~same) & valid) else math.nan,
            "path": str(affinity_path),
        }
        metadata["affinity_module"] = {
            "mode": args.affinity_mode,
            "pair_feature_names": wl_bundle.get("pair_feature_names", []),
            "hidden_dim": args.affinity_hidden_dim,
            "dropout": args.affinity_dropout,
            "supervision_weight": args.affinity_supervision_weight,
            "loss_role": "learned pair-level structural affinity weights same-label contrastive positives; BCE stabilizes pair similarity from graph labels during training",
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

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
        node_label_mask=args.node_label_mask_name,
        node_label_mask_scope=args.node_label_mask_scope,
        wl_node_label_mask=args.wl_node_label_mask_name,
        gin_node_label_mask=args.gin_node_label_mask_name,
    )


def resolve_models(requested: str, dataset: TUDataset) -> list[str]:
    if requested == "auto":
        return ["gine"] if dataset.num_edge_features > 0 else ["gin"]
    if requested == "both":
        return ["gin", "gine"]
    if requested == "all":
        return ["gin", "gine", "dgcnn", "gcn", "graphsage", "gat", "pna"]
    return [requested]


def write_summary_csv(records: list[TrainRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(records[0]).keys()), lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def plot_matrix_panel(
    ax,
    matrix: np.ndarray,
    classes: list[int] | list[str],
    title: str,
    *,
    cmap: str,
    vmin: float,
    vmax: float,
    fmt: str = ".2f",
) -> None:
    if matrix.size == 0:
        ax.axis("off")
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.text(0.5, 0.5, "NA", ha="center", va="center", fontsize=8)
        return
    if abs(vmax - vmin) < 1.0e-12:
        vmax = vmin + 1.0e-6
    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels([str(item) for item in classes], fontsize=6)
    ax.set_yticklabels([str(item) for item in classes], fontsize=6)
    ax.tick_params(length=0)
    ax.set_title(title, fontsize=9, fontweight="bold")
    threshold = (vmin + vmax) / 2.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "black" if matrix[i, j] > threshold else "white"
            ax.text(
                j,
                i,
                format(float(matrix[i, j]), fmt),
                ha="center",
                va="center",
                fontsize=6.4,
                fontweight="bold",
                color=color,
            )
    for spine in ax.spines.values():
        spine.set_visible(False)


def covariance_info_for_order(covariances: dict, order: int, h3: int) -> tuple[str, dict | None]:
    candidates = [f"{order}-WL", f"Soft {order}-WL"]
    if order == 3 and h3 == 0:
        candidates = ["3-WL(h=0)", "Soft 3-WL(h=0)", *candidates]
    for name in candidates:
        info = covariances.get(name)
        if info is not None:
            return name, info
    return f"{order}-WL", None


def find_record(records: list[TrainRecord], dataset: str, *, variant: str | None = None) -> TrainRecord | None:
    candidates = [record for record in records if record.dataset == dataset]
    if variant is not None:
        candidates = [record for record in candidates if record.variant == variant]
    return candidates[0] if candidates else None


def find_variant_record(records: list[TrainRecord], dataset: str) -> TrainRecord | None:
    preferred = ["learned_wlcl", "wlcl"]
    for variant in preferred:
        record = find_record(records, dataset, variant=variant)
        if record is not None:
            return record
    for record in records:
        if record.dataset == dataset and record.variant != "baseline":
            return record
    return None


def plot_figure4_report(records: list[TrainRecord], args, out_dir: Path) -> Path | None:
    datasets = []
    for dataset_name in args.datasets:
        if find_record(records, dataset_name, variant="baseline") and find_variant_record(records, dataset_name):
            datasets.append(dataset_name)
    if not datasets:
        return None

    contrastive_name = "Learned-WLCL" if args.affinity_mode == "learned" else "Scaler-WLCL"
    gate_column = "Learned affinity" if args.affinity_mode == "learned" else "WL scaler"
    figure_filename = (
        "figure4_learned_affinity_report.png"
        if args.affinity_mode == "learned"
        else "figure4_wl_scaler_report.png"
    )
    fig_height = 2.35 * len(datasets) + 1.20
    header_fraction = 0.95 / fig_height
    fig = plt.figure(figsize=(22, fig_height))
    grid = fig.add_gridspec(
        len(datasets),
        6,
        left=0.035,
        right=0.99,
        top=1.0 - header_fraction,
        bottom=0.055,
        wspace=0.42,
        hspace=0.55,
        width_ratios=[1.28, 1.0, 1.0, 1.0, 0.92, 1.22],
    )
    fig.suptitle(
        f"GIN vs GIN+{contrastive_name} with 1/2/3-WL h={args.h1}/{args.h2}/{args.h3}",
        fontsize=16,
        fontweight="bold",
        y=1.0 - (0.13 / fig_height),
    )
    fig.text(
        0.5,
        1.0 - (0.43 / fig_height),
        (
            f"Pair gate input: WL similarities + connected components, size, triangles, cycle rank. "
            f"Mode={args.affinity_mode}, max_graphs={args.max_graphs}, max_nodes={args.max_nodes}, "
            f"{args.cv_folds or args.splits} split(s), {args.epochs} epochs."
            if args.affinity_mode == "learned"
            else (
                f"WLCL weights come from WL covariance informativeness. "
                f"Mode={args.affinity_mode}, max_graphs={args.max_graphs}, max_nodes={args.max_nodes}, "
                f"{args.cv_folds or args.splits} split(s), {args.epochs} epochs."
            )
        ),
        ha="center",
        va="center",
        fontsize=8,
        color="#444444",
    )

    column_titles = [
        "Dataset / overall",
        "1-WL covariance",
        "2-WL covariance",
        "3-WL covariance",
        gate_column,
        "Per-class test accuracy",
    ]

    for row, dataset_name in enumerate(datasets):
        baseline = find_record(records, dataset_name, variant="baseline")
        variant = find_variant_record(records, dataset_name)
        metadata_path = out_dir / f"wl_{safe_name(dataset_name)}.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}

        axes = [fig.add_subplot(grid[row, col]) for col in range(6)]
        if row == 0:
            for ax, title in zip(axes, column_titles):
                ax.set_title(title, fontsize=9, fontweight="bold", pad=14)

        ax = axes[0]
        ax.axis("off")
        delta = variant.test_acc_mean - baseline.test_acc_mean
        delta_color = "#00876c" if delta >= 0 else "#c43b3b"
        display_name = "PTC_MR (PTC)" if dataset_name == "PTC_MR" else dataset_name
        ax.text(0.0, 0.90, display_name, fontsize=9.2, fontweight="bold", ha="left", va="top")
        ax.text(0.0, 0.67, f"GIN:  {baseline.test_acc_mean:.3f}", fontsize=8, ha="left", va="top")
        ax.text(0.0, 0.50, f"WLCL: {variant.test_acc_mean:.3f}", fontsize=8, ha="left", va="top")
        ax.text(0.0, 0.33, f"Delta: {delta:+.3f}", fontsize=8, fontweight="bold", color=delta_color, ha="left", va="top")
        ax.text(
            0.0,
            0.12,
            f"selected={variant.selected_graphs}, max_nodes={variant.max_nodes_selected}",
            fontsize=6.3,
            color="#666666",
            ha="left",
            va="top",
        )

        covariances = metadata.get("covariances", {})
        cov_values = []
        for order in [1, 2, 3]:
            _, info = covariance_info_for_order(covariances, order, args.h3)
            if info is not None:
                values = np.asarray(info["matrix"], dtype=float)
                values = values[np.isfinite(values)]
                if values.size:
                    cov_values.append(values)
        if cov_values:
            cov_vmin = float(min(np.min(item) for item in cov_values))
            cov_vmax = float(max(np.max(item) for item in cov_values))
        else:
            cov_vmin, cov_vmax = 0.0, 1.0

        for col, order in enumerate([1, 2, 3], start=1):
            order_name, info = covariance_info_for_order(covariances, order, args.h3)
            if info is None:
                plot_matrix_panel(axes[col], np.asarray([]), [], order_name, cmap="viridis", vmin=0.0, vmax=1.0)
                continue
            plot_matrix_panel(
                axes[col],
                np.asarray(info["matrix"], dtype=float),
                [int(item) for item in info["classes"]],
                order_name,
                cmap="viridis",
                vmin=cov_vmin,
                vmax=cov_vmax,
            )

        learned = metadata.get("learned_affinities", {})
        affinity_info = learned.get(variant.model) or (next(iter(learned.values())) if learned else None)
        if affinity_info:
            plot_matrix_panel(
                axes[4],
                np.asarray(affinity_info["matrix"], dtype=float),
                [int(item) for item in affinity_info["classes"]],
                "a_ij",
                cmap="YlGnBu",
                vmin=0.0,
                vmax=1.0,
            )
            axes[4].set_xlabel(
                f"same {affinity_info.get('same_label_mean', math.nan):.2f} / diff {affinity_info.get('different_label_mean', math.nan):.2f}",
                fontsize=6,
            )
        else:
            npz_path = metadata.get("npz", "")
            if npz_path and Path(npz_path).exists():
                npz_data = np.load(npz_path)
                scalers = np.asarray(npz_data["class_scalers"], dtype=float)
                if "kernel_names" in npz_data:
                    orders = [str(item) for item in npz_data["kernel_names"]]
                else:
                    orders = [f"{int(order)}WL" for order in npz_data["orders"]]
                plot_matrix_panel(
                    axes[4],
                    scalers,
                    list(range(scalers.shape[0])),
                    "WL scaler",
                    cmap="YlGnBu",
                    vmin=0.0,
                    vmax=max(1.0e-6, float(np.max(scalers))),
                )
                axes[4].set_xticks(range(len(orders)))
                axes[4].set_xticklabels(orders, fontsize=6)
            else:
                plot_matrix_panel(axes[4], np.asarray([]), [], "a_ij", cmap="YlGnBu", vmin=0.0, vmax=1.0)

        ax = axes[5]
        ax.axis("off")
        base_means = json.loads(baseline.per_class_test_acc_mean)
        var_means = json.loads(variant.per_class_test_acc_mean)
        labels = sorted(set(base_means) | set(var_means), key=lambda item: int(item))
        ax.text(0.02, 0.90, "class   GIN   WLCL  delta", family="monospace", fontsize=6.8, fontweight="bold")
        y = 0.72
        for label in labels:
            base = float(base_means.get(label, math.nan))
            current = float(var_means.get(label, math.nan))
            class_delta = current - base
            color = "#00876c" if class_delta >= 0 else "#c43b3b"
            ax.text(
                0.02,
                y,
                f"{int(label):>5}  {base:>5.3f} {current:>5.3f} {class_delta:>+6.3f}",
                family="monospace",
                fontsize=6.8,
                color=color,
            )
            y -= 0.18

    out_path = out_dir / figure_filename
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_report(records: list[TrainRecord], process_log: list[str], args, out_dir: Path, failures: list[dict]) -> Path:
    report_path = out_dir / "GIN_GINE_WL_REPORT.md"
    figure_candidates = [
        out_dir / "figure4_wl_scaler_report.png",
        out_dir / "figure4_learned_affinity_report.png",
    ]
    figure_path = next((path for path in figure_candidates if path.exists()), None)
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
            "When `--affinity-mode learned` is enabled, WLCL uses a learned pair-level structural affinity gate:",
            "",
            "```text",
            "x_ij = [K_ij^1WL, K_ij^2WL, K_ij^3WL, |cc_i-cc_j|, |log n_i-log n_j|, |tri_i-tri_j|, |cycle_i-cycle_j|]",
            "a_ij = sigmoid(MLP(x_ij))",
            "q_ij = a_ij / sum_p a_ip  for same-label positives p != i",
            "```",
            "",
            "The affinity head is trained only as a pair-similarity/gating module. It is not used at inference, and it does not replace the graph classifier head.",
            "",
            "When `--wl-match-mode soft` is enabled, each WL color receives an embedding initialized as a random 128-dimensional vector by default. After the color count is known, the code estimates the mean and standard deviation of random unit color-vector dot products and sets `tau = mean + 1 std`.",
            "",
            "```text",
            "s_G = normalize(sum_c count_G(c) e_c)",
            "dot_GH = s_G^T s_H",
            "K_soft(G,G) = 1",
            "K_soft(G,H) = alpha * max(0, (dot_GH - tau) / (1 - tau))  for G != H",
            "```",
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
            f"- Node label mask: {args.node_label_mask_name}",
            f"- Node label mask scope: {args.node_label_mask_scope}",
            f"- WL node label mask: {args.wl_node_label_mask_name}",
            f"- GIN node label mask: {args.gin_node_label_mask_name}",
            f"- WL orders: {', '.join(str(x) for x in args.wl_orders)}",
            f"- WL match mode: {args.wl_match_mode}",
            f"- WL h1/h2/h3: {args.h1}/{args.h2}/{args.h3}",
            f"- Soft WL dim/alpha/epochs/samples/negatives/init: {args.soft_wl_dim}/{args.soft_wl_alpha}/{args.soft_wl_epochs}/{args.soft_wl_samples_per_graph}/{args.soft_wl_negatives}/{args.soft_wl_init_mode}",
            f"- Affinity mode: {args.affinity_mode}",
            f"- Affinity hidden/dropout/supervision: {args.affinity_hidden_dim}/{args.affinity_dropout}/{args.affinity_supervision_weight}",
            f"- Max graphs: {args.max_graphs}",
            f"- Max nodes: {args.max_nodes}",
            f"- Max 3-WL nodes: {args.max_3wl_nodes}",
            f"- Partial 3-WL node threshold: {args.partial_3wl_node_threshold if args.partial_3wl_node_threshold > 0 else 'disabled'}",
            f"- Contrastive weight: {args.contrastive_weight}",
            f"- Hard negative quantile: {args.hard_quantile}",
            f"- Negative schemes: {', '.join(args.negative_schemes) if args.negative_schemes else 'none'}",
            f"- Negative noise std/samples/max-ratio: {args.negative_noise_std}/{args.negative_noise_samples}/{args.negative_noise_max_ratio}",
            f"- Negative weights random/hard/dimdrop/projected: {args.random_negative_weight}/{args.hard_negative_noise_weight}/{args.dimdrop_negative_weight}/{args.projected_negative_weight}",
            f"- Projected hard alpha/beta/semantic-margin: {args.projected_negative_alpha}/{args.projected_negative_beta}/{args.projected_negative_semantic_margin}",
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
            if metadata.get("learned_affinities"):
                lines.extend(["#### Learned Structural Affinity", ""])
                for model_name, affinity_info in metadata["learned_affinities"].items():
                    lines.extend(
                        [
                            f"##### {model_name}",
                            f"- Same-label mean: {format_float(affinity_info.get('same_label_mean', math.nan))}",
                            f"- Different-label mean: {format_float(affinity_info.get('different_label_mean', math.nan))}",
                            "```text",
                            matrix_block(affinity_info["classes"], affinity_info["matrix"]),
                            "```",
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
            kernel_names = metadata.get("kernel_names") or [f"{order}-WL" for order in orders]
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
                header = "| Class | " + " | ".join(str(name) for name in kernel_names[: len(scaler_rows[0]) - 1]) + " |"
                sep = "|---:|" + "".join("---:|" for _ in range(len(scaler_rows[0]) - 1))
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
            f"- Figure-4 PNG: `{figure_path.as_posix()}`" if figure_path else "- Figure-4 PNG: `not generated`",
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
    parser.add_argument("--models", choices=["auto", "gin", "gine", "dgcnn", "gcn", "graphsage", "gat", "pna", "both", "all"], default="auto")
    parser.add_argument("--max-graphs", type=int, default=None)
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--degree-cap", type=int, default=100)
    parser.add_argument("--feature-policy", choices=["auto", "gin-paper", "degree", "constant", "provided"], default="gin-paper")
    parser.add_argument("--node-label-mask", nargs="*", type=int, default=[])
    parser.add_argument("--node-label-mask-name", type=str, default="")
    parser.add_argument("--node-label-mask-scope", choices=["both", "wl", "gin"], default="both")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--splits", type=int, default=1)
    parser.add_argument("--cv-folds", type=int, default=0)
    parser.add_argument("--cv-fold-index", type=int, default=None)
    parser.add_argument("--cv-protocol", choices=["nested", "paper"], default="nested")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--pooling", choices=["auto", "add", "mean"], default="auto")
    parser.add_argument("--sortpool-k", type=int, default=30)
    parser.add_argument("--gat-heads", type=int, default=4)
    parser.add_argument("--projection-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr-decay-step", type=int, default=50)
    parser.add_argument("--lr-decay-gamma", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--wl-orders", nargs="*", type=int, default=[1, 2, 3])
    parser.add_argument("--h1", type=int, default=3)
    parser.add_argument("--h2", type=int, default=2)
    parser.add_argument("--h3", type=int, default=2)
    parser.add_argument("--max-3wl-nodes", type=int, default=18)
    parser.add_argument("--max-3wl-work", type=int, default=0)
    parser.add_argument("--partial-3wl-node-threshold", type=int, default=0)
    parser.add_argument("--wl-score-floor", type=float, default=0.02)
    parser.add_argument("--wl-match-mode", choices=["hard", "soft"], default="hard")
    parser.add_argument("--soft-wl-dim", type=int, default=128)
    parser.add_argument("--soft-wl-alpha", type=float, default=1.0)
    parser.add_argument("--soft-wl-epochs", type=int, default=5)
    parser.add_argument("--soft-wl-samples-per-graph", type=int, default=64)
    parser.add_argument("--soft-wl-negatives", type=int, default=5)
    parser.add_argument("--soft-wl-batch-size", type=int, default=65536)
    parser.add_argument("--soft-wl-lr", type=float, default=0.01)
    parser.add_argument("--soft-wl-temperature", type=float, default=1.0)
    parser.add_argument("--soft-wl-weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--soft-wl-seed", type=int, default=None)
    parser.add_argument("--soft-wl-device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--soft-wl-init-mode", choices=["normal", "equal", "simplex", "orthogonal"], default="normal")
    parser.add_argument("--soft-wl-save-hard-reference", action="store_true")
    parser.add_argument("--affinity-mode", choices=["fixed", "learned"], default="fixed")
    parser.add_argument("--affinity-hidden-dim", type=int, default=32)
    parser.add_argument("--affinity-dropout", type=float, default=0.1)
    parser.add_argument("--affinity-supervision-weight", type=float, default=0.2)
    parser.add_argument("--contrastive-weight", type=float, default=0.1)
    parser.add_argument("--contrastive-tau", type=float, default=0.2)
    parser.add_argument("--wl-tau", type=float, default=0.2)
    parser.add_argument("--hard-quantile", type=float, default=0.9)
    parser.add_argument("--hard-logit-boost", type=float, default=1.0)
    parser.add_argument("--hard-margin", type=float, default=0.0)
    parser.add_argument("--hard-margin-weight", type=float, default=1.0)
    parser.add_argument(
        "--negative-schemes",
        nargs="*",
        choices=[
            "random_noise",
            "hard_noise",
            "dimdrop_noise",
            "projected_hard_noise",
            "filtered_random_noise",
            "dimdrop_projected_noise",
            "adaptive_dim_projected_noise",
            "balanced_hard_mixup",
            "prototype_margin",
            "compact_prototype_margin",
            "prototype_nce",
            "balanced_prototype_nce",
            "ambiguous_hard_filter",
            "negative_uniformity",
            "supervised_supcon",
            "reliable_negative_separation",
            "debiased_negative_uniformity",
            "prototype_reliable_uniformity",
            "safe_negative_uniformity",
            "ranked_negative_margin",
            "gated_ranked_negative_margin",
            "mochi_hard_mixup",
        ],
        default=[],
        help="Synthetic negative-pair augmentations added to WLCL training.",
    )
    parser.add_argument("--negative-noise-std", type=float, default=0.05)
    parser.add_argument("--negative-noise-samples", type=int, default=1)
    parser.add_argument("--negative-noise-max-ratio", type=float, default=0.5)
    parser.add_argument("--random-negative-weight", type=float, default=0.2)
    parser.add_argument("--hard-negative-noise-weight", type=float, default=0.2)
    parser.add_argument("--dimdrop-negative-weight", type=float, default=0.2)
    parser.add_argument("--projected-negative-weight", type=float, default=0.2)
    parser.add_argument("--projected-negative-alpha", type=float, default=0.05)
    parser.add_argument("--projected-negative-beta", type=float, default=0.25)
    parser.add_argument("--projected-negative-semantic-margin", type=float, default=0.0)
    parser.add_argument("--dimdrop-top-frac", type=float, default=0.25)
    parser.add_argument("--dimdrop-loss-margin", type=float, default=0.02)
    parser.add_argument("--independent-noise-multiplier", type=float, default=3.0)
    parser.add_argument("--adaptive-important-noise-multiplier", type=float, default=2.0)
    parser.add_argument("--adaptive-unimportant-noise-multiplier", type=float, default=0.25)
    parser.add_argument("--balanced-mixup-alpha", type=float, default=0.2)
    parser.add_argument("--balanced-mixup-noise-std", type=float, default=0.0)
    parser.add_argument("--ambiguous-negative-suppression", type=float, default=0.5)
    parser.add_argument("--reliable-negative-power", type=float, default=1.0)
    parser.add_argument("--reliable-negative-floor", type=float, default=0.05)
    parser.add_argument("--reliable-prototype-weight", type=float, default=0.5)
    parser.add_argument("--reliable-uniformity-weight", type=float, default=1.0)
    parser.add_argument("--reliable-prototype-temperature", type=float, default=0.2)
    parser.add_argument("--anchor-gate-temperature", type=float, default=0.1)
    parser.add_argument("--negative-anchor-budget", type=float, default=0.05)
    parser.add_argument("--negative-weight-warmup-epochs", type=int, default=0)
    parser.add_argument("--negative-weight-start-scale", type=float, default=1.0)
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument("--no-figure4", action="store_true")
    parser.add_argument("--no-cuda", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.soft_wl_seed is None:
        args.soft_wl_seed = args.seed
    node_label_mask = set(int(item) for item in args.node_label_mask)
    if args.node_label_mask_name:
        args.node_label_mask_name = args.node_label_mask_name
    elif node_label_mask:
        args.node_label_mask_name = "mask_" + "_".join(str(item) for item in sorted(node_label_mask))
    else:
        args.node_label_mask_name = "none"
    wl_node_label_mask = node_label_mask if args.node_label_mask_scope in {"both", "wl"} else set()
    gin_node_label_mask = node_label_mask if args.node_label_mask_scope in {"both", "gin"} else set()
    args.wl_node_label_mask_name = args.node_label_mask_name if wl_node_label_mask else "none"
    args.gin_node_label_mask_name = args.node_label_mask_name if gin_node_label_mask else "none"
    run_name = args.run_name or time.strftime("%Y%m%d_%H%M%S")
    out_dir = args.results_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    soft_wl_device = resolve_soft_wl_device(args.soft_wl_device, args.no_cuda)
    process_log = [
        f"Using device: {device}",
        f"Using soft-WL device: {soft_wl_device}",
        "Using PyG message-passing backbones as the local GNN implementation.",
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
                    partial_3wl_node_threshold=args.partial_3wl_node_threshold,
                    score_floor=args.wl_score_floor,
                    hard_quantile=args.hard_quantile,
                    node_label_mask=wl_node_label_mask,
                    node_label_mask_name=args.wl_node_label_mask_name,
                    wl_match_mode=args.wl_match_mode,
                    soft_wl_dim=args.soft_wl_dim,
                    soft_wl_alpha=args.soft_wl_alpha,
                    soft_wl_epochs=args.soft_wl_epochs,
                    soft_wl_samples_per_graph=args.soft_wl_samples_per_graph,
                    soft_wl_negatives=args.soft_wl_negatives,
                    soft_wl_batch_size=args.soft_wl_batch_size,
                    soft_wl_lr=args.soft_wl_lr,
                    soft_wl_temperature=args.soft_wl_temperature,
                    soft_wl_weight_decay=args.soft_wl_weight_decay,
                    soft_wl_seed=args.soft_wl_seed,
                    soft_wl_device=soft_wl_device,
                    soft_wl_init_mode=args.soft_wl_init_mode,
                    soft_wl_save_hard_reference=args.soft_wl_save_hard_reference,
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
                    node_label_mask=gin_node_label_mask,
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
    figure4_path = None
    if not args.no_figure4:
        figure4_path = plot_figure4_report(records, args, out_dir)
        if figure4_path is not None:
            process_log.append(f"Saved Figure-4-style learned affinity report to {figure4_path}.")
    report_path = write_report(records, process_log, args, out_dir, failures)
    print(f"Saved summary CSV to {summary_csv}")
    print(f"Saved summary JSON to {summary_json}")
    if figure4_path is not None:
        print(f"Saved Figure-4-style PNG to {figure4_path}")
    print(f"Saved report to {report_path}")
    if failures:
        print("Failures/skips:")
        for failure in failures:
            print(f"  {failure['dataset']}: {failure['message']}")


if __name__ == "__main__":
    main()
