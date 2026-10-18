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

from disagreement_augmentation import disagreement_augmentation_loss
from node_addition_hard_negatives import (
    build_class_pair_wl_separability,
    build_node_label_sampling_table,
    compute_validation_gradient_reference,
    cross_class_node_addition_hard_negative_loss,
    node_addition_hard_negative_loss,
)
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


def initial_wl2_colors(
    graphs: list[dict], pair_mode: str = "ordered"
) -> list[dict[tuple[int, int], int]]:
    if pair_mode not in {"ordered", "unordered"}:
        raise ValueError(f"unknown 2-WL pair mode: {pair_mode}")
    mapping = {}
    colors = []
    for graph in graphs:
        graph_colors = {}
        labels = graph["labels"]
        for u in graph_nodes(graph):
            neigh = set(graph["adj"][u])
            for v in graph_nodes(graph):
                if pair_mode == "unordered" and v < u:
                    continue
                endpoints = (labels[u], labels[v])
                if pair_mode == "unordered":
                    endpoints = tuple(sorted(endpoints))
                signature = (*endpoints, u == v, v in neigh)
                graph_colors[(u, v)] = compress_one(signature, mapping)
        colors.append(graph_colors)
    return colors


def wl2_features(
    graphs: list[dict], h: int, pair_mode: str = "ordered"
) -> list[dict[tuple[int, int], int]]:
    """Pair-color histograms, including diagonal pairs at every round.

    Unordered mode counts each {u,v} once and symmetrizes both endpoint labels
    and each joint replacement message {c({u,w}), c({w,v})}. Merely retaining
    the upper triangle of ordered colors would depend on vertex numbering.
    """
    if pair_mode == "unordered":
        return wl2_unordered_features(graphs, h)
    colors = initial_wl2_colors(graphs, pair_mode=pair_mode)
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


def wl2_unordered_features(graphs: list[dict], h: int) -> list[dict[tuple[int, int], int]]:
    colors = initial_wl2_colors(graphs, pair_mode="unordered")
    features = [Counter({(0, c): n for c, n in Counter(row.values()).items()}) for row in colors]
    for t in range(1, h + 1):
        # One radix across the entire graph collection encodes color pairs
        # injectively; NumPy computes the same multiset counts as Counter.
        radix = 1 + max((c for row in colors for c in row.values()), default=0)
        mapping = {}
        new_colors = []
        for graph, graph_colors in zip(graphs, colors):
            nodes = graph_nodes(graph)
            indices = {node: idx for idx, node in enumerate(nodes)}
            matrix = np.empty((len(nodes), len(nodes)), dtype=np.int64)
            for (u, v), color in graph_colors.items():
                i, j = indices[u], indices[v]
                matrix[i, j] = matrix[j, i] = color
            next_colors = {}
            for i, u in enumerate(nodes):
                for j in range(i, len(nodes)):
                    messages = np.minimum(matrix[i], matrix[j]) * radix + np.maximum(matrix[i], matrix[j])
                    values, counts = np.unique(messages, return_counts=True)
                    signature = (int(matrix[i, j]), tuple(zip(values.tolist(), counts.tolist())))
                    next_colors[(u, nodes[j])] = compress_one(signature, mapping)
            new_colors.append(next_colors)
        colors = new_colors
        for idx, graph_colors in enumerate(colors):
            features[idx].update({(t, c): n for c, n in Counter(graph_colors.values()).items()})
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
        learn_order_scalars: bool = False,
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
        semantic_negative_k: int = 4,
        semantic_negative_bandwidth: float = 0.5,
        semantic_negative_max_overshoot: float = 0.0,
        semantic_negative_mix: float = 0.5,
        semantic_negative_temperature: float = 0.2,
        semantic_logit_margin: float = 0.2,
        semantic_negative_std_scale: float = 1.0,
        semantic_negative_min_gap: float = 0.0,
        semantic_bridge_alpha: float = 0.75,
        semantic_positive_quantile: float = 0.25,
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
        self.learn_order_scalars = bool(learn_order_scalars)
        if self.learn_order_scalars and affinity_mode != "fixed":
            raise ValueError("learned WL order scalars require fixed affinity mode")
        if class_scalers.ndim != 2 or class_scalers.size(1) != kernels.size(0):
            raise ValueError(
                "class_scalers must have one column per WL kernel: "
                f"got {tuple(class_scalers.shape)} for {int(kernels.size(0))} kernels"
            )
        if self.learn_order_scalars:
            # Independent sigmoid parameters keep each scalar in [0, 1]
            # without forcing the two WL orders to sum to one. Zero logits give
            # the neutral 0.5/0.5 initialization for the two-order CA profile.
            self.order_scalar_logits = nn.Parameter(
                torch.zeros(int(kernels.size(0)), dtype=torch.float, device=kernels.device)
            )
        else:
            self.register_parameter("order_scalar_logits", None)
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
        self.semantic_negative_k = max(1, int(semantic_negative_k))
        self.semantic_negative_bandwidth = max(0.0, float(semantic_negative_bandwidth))
        self.semantic_negative_max_overshoot = max(0.0, float(semantic_negative_max_overshoot))
        self.semantic_negative_mix = min(1.0, max(0.0, float(semantic_negative_mix)))
        self.semantic_negative_temperature = max(1.0e-6, float(semantic_negative_temperature))
        self.semantic_logit_margin = max(0.0, float(semantic_logit_margin))
        self.semantic_negative_std_scale = max(0.0, float(semantic_negative_std_scale))
        self.semantic_negative_min_gap = max(0.0, float(semantic_negative_min_gap))
        self.semantic_bridge_alpha = min(1.0, max(0.0, float(semantic_bridge_alpha)))
        self.semantic_positive_quantile = min(1.0, max(0.0, float(semantic_positive_quantile)))
        self.semantic_training_progress = 0.0
        # The semantic memory is fold-local and is populated only by examples
        # observed through the training loader. Validation and test labels
        # therefore never enter the queue.
        self.register_buffer(
            "semantic_negative_memory",
            torch.zeros((int(kernels.size(1)), 0), dtype=torch.float, device=kernels.device),
        )
        self.register_buffer(
            "semantic_negative_memory_labels",
            torch.full((int(kernels.size(1)),), -1, dtype=torch.long, device=kernels.device),
        )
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

    def order_scalar_weights(self) -> torch.Tensor:
        """Return the two weights learned independently by this dataset model."""
        if self.order_scalar_logits is None:
            return torch.ones(
                int(self.kernels.size(0)),
                dtype=self.class_scalers.dtype,
                device=self.class_scalers.device,
            )
        return torch.sigmoid(self.order_scalar_logits)

    def effective_class_scalers(self) -> torch.Tensor:
        """Return the scaler matrix consumed by order-wise loss and node-add code."""
        if self.order_scalar_logits is None:
            return self.class_scalers
        # The same two trainable scalars apply to every graph in this dataset
        # model. Expansion preserves the existing [class, order] interface
        # without introducing extra class-specific trainable weights.
        return self.order_scalar_weights().view(1, -1).expand_as(self.class_scalers)

    def order_scalar_metrics(self) -> dict[str, float]:
        if self.order_scalar_logits is None:
            return {}
        weights = self.order_scalar_weights().detach().cpu()
        return {
            f"learned_order_weight_{index + 1}wl": float(weight)
            for index, weight in enumerate(weights)
        }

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

    def _stable_hard_noise_weights(
        self,
        z: torch.Tensor,
        pos_mask: torch.Tensor,
        hard_pair_weights: torch.Tensor,
        reliability_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        metrics = {
            "stable_filtered_hard_noise_gate_mean": 0.0,
            "stable_filtered_hard_noise_active_anchors": 0.0,
        }
        weights = hard_pair_weights.float().clamp(min=0.0) * reliability_weights.float().clamp(min=0.0)
        weights = weights.masked_fill(torch.eye(z.size(0), dtype=torch.bool, device=z.device), 0.0)
        row_weight = weights.sum(dim=1)
        usable = row_weight > 1.0e-12
        if not usable.any() or not pos_mask.any():
            return torch.zeros_like(weights), metrics

        cosine = z @ z.t()
        pos_weights = pos_mask.float()
        pos_count = pos_weights.sum(dim=1)
        has_pos = pos_count > 1.0e-12
        pos_center = (cosine * pos_weights).sum(dim=1) / pos_count.clamp_min(1.0e-12)
        neg_center = (cosine * weights).sum(dim=1) / row_weight.clamp_min(1.0e-12)
        pos_var = ((cosine - pos_center.view(-1, 1)).pow(2) * pos_weights).sum(dim=1)
        pos_var = pos_var / pos_count.clamp_min(1.0e-12)
        separation_gate = torch.sigmoid((pos_center - neg_center) / self.anchor_gate_temperature)
        stability_gate = torch.sigmoid((pos_center - pos_var - self.hard_margin) / self.anchor_gate_temperature)
        gate = torch.where(has_pos & usable, separation_gate * stability_gate, torch.zeros_like(row_weight)).detach()
        if self.ambiguous_negative_suppression > 0.0:
            gate = torch.where(
                gate >= self.ambiguous_negative_suppression,
                gate,
                torch.zeros_like(gate),
            )
        active = gate > 1.0e-12
        if not active.any():
            return torch.zeros_like(weights), metrics
        metrics["stable_filtered_hard_noise_gate_mean"] = float(gate[active].detach().mean().cpu())
        metrics["stable_filtered_hard_noise_active_anchors"] = float(active.detach().sum().cpu())
        return weights * gate.view(-1, 1), metrics

    def _contextual_semihard_weights(
        self,
        z: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
        hard_pair_weights: torch.Tensor,
        reliability_weights: torch.Tensor,
        *,
        bandpass: bool,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Select CA-semantic, representation-semi-hard negatives per anchor.

        ``hard_pair_weights`` is computed from the context-aware WL graph
        kernels before this method is called. It therefore defines the
        semantic candidate set and is also the primary ranking signal. The
        current GNN cosine only retains a stable semi-hard band and breaks ties
        inside that CA-semantic candidate set.

        The band-pass variant additionally discounts extremely context-similar
        cross-class pairs with the complementary CA reliability score. This
        avoids over-emphasising label-boundary pairs that look nearly identical
        under the context view.
        """
        prefix = "contextual_bandpass_noise" if bandpass else "contextual_semihard_noise"
        metrics = {
            f"{prefix}_anchors": 0.0,
            f"{prefix}_selected_pairs": 0.0,
            f"{prefix}_semantic_weight_mean": 0.0,
            f"{prefix}_cosine_mean": 0.0,
        }
        eye = torch.eye(z.size(0), dtype=torch.bool, device=z.device)
        semantic = hard_pair_weights.detach().float().clamp(min=0.0) * neg_mask.float()
        semantic = semantic.masked_fill(eye, 0.0)
        if bandpass:
            semantic = semantic * reliability_weights.detach().float().clamp(min=0.0)
        if semantic.sum().item() <= 1.0e-12 or not pos_mask.any():
            return torch.zeros_like(semantic), metrics

        with torch.no_grad():
            cosine = z.detach() @ z.detach().t()
            pos_weight = pos_mask.float()
            pos_count = pos_weight.sum(dim=1)
            pos_center = (cosine * pos_weight).sum(dim=1) / pos_count.clamp_min(1.0e-12)
            lower = pos_center.view(-1, 1) - self.semantic_negative_bandwidth
            upper = pos_center.view(-1, 1) + self.semantic_negative_max_overshoot
            candidate = (
                (semantic > 1.0e-12)
                & (pos_count.view(-1, 1) > 0.0)
                & (cosine >= lower)
                & (cosine <= upper)
            )
            # Context-aware similarity remains dominant. GNN similarity only
            # orders candidates of comparable contextual hardness.
            representation_tie_break = torch.sigmoid((cosine - lower) / self.anchor_gate_temperature)
            score = semantic * representation_tie_break * candidate.float()
            k = min(self.semantic_negative_k, max(1, int(score.size(1))))
            top_values, top_indices = torch.topk(score, k=k, dim=1)
            selected = torch.zeros_like(score)
            selected.scatter_(1, top_indices, top_values)
            selected = torch.where(selected > 1.0e-12, selected, torch.zeros_like(selected))
            selected_mask = selected > 1.0e-12
            active = selected_mask.any(dim=1)
            if not active.any():
                return torch.zeros_like(selected), metrics
            metrics[f"{prefix}_anchors"] = float(active.sum().cpu())
            metrics[f"{prefix}_selected_pairs"] = float(selected_mask.sum().cpu())
            metrics[f"{prefix}_semantic_weight_mean"] = float(semantic[selected_mask].mean().cpu())
            metrics[f"{prefix}_cosine_mean"] = float(cosine[selected_mask].mean().cpu())
        return selected, metrics

    def _contextual_infonce_negative_mask(
        self,
        affinity: torch.Tensor,
        neg_mask: torch.Tensor,
        *,
        bandpass: bool,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Sample the InfoNCE denominator using CA semantic affinity."""
        prefix = "contextual_infonce_bandpass" if bandpass else "contextual_infonce_topk"
        metrics = {
            f"{prefix}_anchors": 0.0,
            f"{prefix}_selected_pairs": 0.0,
            f"{prefix}_affinity_mean": 0.0,
        }
        with torch.no_grad():
            semantic_affinity = affinity.detach().float().clamp(0.0, 1.0)
            if bandpass:
                score = semantic_affinity * (1.0 - semantic_affinity)
            else:
                score = semantic_affinity
            if "ambiguous_hard_filter" in self.negative_schemes and self.ambiguous_negative_suppression > 0.0:
                score = score * (1.0 - self.ambiguous_negative_suppression * semantic_affinity)
            score = score.masked_fill(~neg_mask, float("-inf"))
            k = min(self.semantic_negative_k, max(1, int(score.size(1))))
            top_values, top_indices = torch.topk(score, k=k, dim=1)
            selected = torch.zeros_like(neg_mask)
            selected.scatter_(1, top_indices, torch.isfinite(top_values))
            selected &= neg_mask
            active = selected.any(dim=1)
            if selected.any():
                metrics[f"{prefix}_anchors"] = float(active.sum().cpu())
                metrics[f"{prefix}_selected_pairs"] = float(selected.sum().cpu())
                metrics[f"{prefix}_affinity_mean"] = float(semantic_affinity[selected].mean().cpu())
        return selected, metrics

    def _contextual_positive_band_mask(
        self,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Sample CA-semihard negatives relative to each anchor's positives."""
        prefix = "contextual_infonce_positive_band"
        metrics = {
            f"{prefix}_anchors": 0.0,
            f"{prefix}_selected_pairs": 0.0,
            f"{prefix}_fallback_anchors": 0.0,
            f"{prefix}_positive_center": 0.0,
            f"{prefix}_affinity_mean": 0.0,
        }
        with torch.no_grad():
            semantic_affinity = affinity.detach().float().clamp(0.0, 1.0)
            pos_count = pos_mask.sum(dim=1)
            positive_center = (semantic_affinity * pos_mask.float()).sum(dim=1)
            positive_center = positive_center / pos_count.float().clamp_min(1.0)
            lower = positive_center.view(-1, 1) - self.semantic_negative_bandwidth
            upper = positive_center.view(-1, 1) + self.semantic_negative_max_overshoot
            candidate = (
                neg_mask
                & (pos_count.view(-1, 1) > 0)
                & (semantic_affinity >= lower)
                & (semantic_affinity <= upper)
            )
            # The closest admissible negative below the positive-context center
            # is the CA-semihard sample; representation similarity is not used.
            score = -torch.abs(semantic_affinity - positive_center.view(-1, 1))
            score = score.masked_fill(~candidate, float("-inf"))
            k = min(self.semantic_negative_k, int(score.size(1)))
            top_values, top_indices = torch.topk(score, k=k, dim=1)
            selected = torch.zeros_like(neg_mask)
            selected.scatter_(1, top_indices, torch.isfinite(top_values))
            selected &= candidate
            no_candidate = ~selected.any(dim=1)
            fallback = no_candidate & neg_mask.any(dim=1)
            # Preserve the ordinary denominator when the batch contains no
            # negative in the semantic band; positive-only rows are unsafe.
            selected = torch.where(fallback.view(-1, 1), neg_mask, selected)
            active = selected.any(dim=1)
            if active.any():
                metrics[f"{prefix}_anchors"] = float(active.sum().cpu())
                metrics[f"{prefix}_selected_pairs"] = float(selected.sum().cpu())
                metrics[f"{prefix}_fallback_anchors"] = float(fallback.sum().cpu())
                metrics[f"{prefix}_positive_center"] = float(positive_center[active].mean().cpu())
                metrics[f"{prefix}_affinity_mean"] = float(semantic_affinity[selected].mean().cpu())
        return selected, metrics

    def _contextual_adaptive_band_mask(
        self,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Sample CA-semihard negatives using anchor-local positive dispersion.

        A fixed semantic band is brittle when WL affinities have very different
        scales across datasets or anchors. This variant expands the lower edge
        by the standard deviation of the anchor's positive affinities. If the
        primary band is empty, it still chooses the closest context-safe
        negatives below the upper positive boundary instead of reverting to the
        complete (and potentially false-negative-heavy) denominator.
        """
        prefix = "contextual_infonce_adaptive_band"
        metrics = {
            f"{prefix}_anchors": 0.0,
            f"{prefix}_selected_pairs": 0.0,
            f"{prefix}_fallback_anchors": 0.0,
            f"{prefix}_positive_center": 0.0,
            f"{prefix}_positive_std": 0.0,
            f"{prefix}_affinity_mean": 0.0,
        }
        with torch.no_grad():
            semantic_affinity = affinity.detach().float().clamp(0.0, 1.0)
            pos_float = pos_mask.float()
            pos_count = pos_float.sum(dim=1)
            positive_center = (semantic_affinity * pos_float).sum(dim=1)
            positive_center = positive_center / pos_count.clamp_min(1.0)
            positive_var = (
                (semantic_affinity - positive_center.view(-1, 1)).pow(2) * pos_float
            ).sum(dim=1)
            positive_var = positive_var / pos_count.clamp_min(1.0)
            positive_std = positive_var.clamp_min(0.0).sqrt()

            adaptive_width = self.semantic_negative_bandwidth + positive_std
            lower = positive_center.view(-1, 1) - adaptive_width.view(-1, 1)
            upper = positive_center.view(-1, 1) + self.semantic_negative_max_overshoot
            has_positive = pos_count.view(-1, 1) > 0
            candidate = (
                neg_mask
                & has_positive
                & (semantic_affinity >= lower)
                & (semantic_affinity <= upper)
            )
            safe_candidate = neg_mask & has_positive & (semantic_affinity <= upper)
            score = -torch.abs(semantic_affinity - positive_center.view(-1, 1))

            k = min(self.semantic_negative_k, int(score.size(1)))
            primary_score = score.masked_fill(~candidate, float("-inf"))
            primary_values, primary_indices = torch.topk(primary_score, k=k, dim=1)
            selected = torch.zeros_like(neg_mask)
            selected.scatter_(1, primary_indices, torch.isfinite(primary_values))
            selected &= candidate

            fallback = ~selected.any(dim=1) & neg_mask.any(dim=1)
            fallback_candidates = torch.where(
                safe_candidate.any(dim=1, keepdim=True),
                safe_candidate,
                neg_mask,
            )
            fallback_score = score.masked_fill(~fallback_candidates, float("-inf"))
            fallback_values, fallback_indices = torch.topk(fallback_score, k=k, dim=1)
            fallback_selected = torch.zeros_like(neg_mask)
            fallback_selected.scatter_(1, fallback_indices, torch.isfinite(fallback_values))
            selected = torch.where(fallback.view(-1, 1), fallback_selected, selected)
            selected &= neg_mask

            active = selected.any(dim=1)
            if active.any():
                metrics[f"{prefix}_anchors"] = float(active.sum().cpu())
                metrics[f"{prefix}_selected_pairs"] = float(selected.sum().cpu())
                metrics[f"{prefix}_fallback_anchors"] = float(fallback.sum().cpu())
                metrics[f"{prefix}_positive_center"] = float(positive_center[active].mean().cpu())
                metrics[f"{prefix}_positive_std"] = float(positive_std[active].mean().cpu())
                metrics[f"{prefix}_affinity_mean"] = float(semantic_affinity[selected].mean().cpu())
        return selected, metrics

    def _contextual_lcb_band_mask(
        self,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Select semihard negatives below a positive lower-confidence bound.

        The upper sampling boundary is anchor-local: positive mean minus a
        configurable multiple of positive dispersion and a safety gap. This
        prevents the sampler from treating negatives inside the observed
        positive-affinity distribution as hard negatives. Empty primary bands
        fall back to the most reliable (lowest-affinity) negatives, never to
        the complete denominator.
        """
        prefix = "contextual_infonce_lcb_band"
        metrics = {
            f"{prefix}_anchors": 0.0,
            f"{prefix}_selected_pairs": 0.0,
            f"{prefix}_fallback_anchors": 0.0,
            f"{prefix}_positive_center": 0.0,
            f"{prefix}_positive_std": 0.0,
            f"{prefix}_boundary": 0.0,
            f"{prefix}_affinity_mean": 0.0,
        }
        with torch.no_grad():
            semantic_affinity = affinity.detach().float().clamp(0.0, 1.0)
            pos_float = pos_mask.float()
            pos_count = pos_float.sum(dim=1)
            positive_center = (semantic_affinity * pos_float).sum(dim=1)
            positive_center = positive_center / pos_count.clamp_min(1.0)
            positive_var = (
                (semantic_affinity - positive_center.view(-1, 1)).pow(2) * pos_float
            ).sum(dim=1)
            positive_var = positive_var / pos_count.clamp_min(1.0)
            positive_std = positive_var.clamp_min(0.0).sqrt()
            boundary = (
                positive_center
                - self.semantic_negative_std_scale * positive_std
                - self.semantic_negative_min_gap
            ).clamp(0.0, 1.0)
            lower = boundary.view(-1, 1) - self.semantic_negative_bandwidth
            has_positive = pos_count.view(-1, 1) > 0
            candidate = (
                neg_mask
                & has_positive
                & (semantic_affinity >= lower)
                & (semantic_affinity <= boundary.view(-1, 1))
            )
            # Primary samples are closest to the safe boundary from below.
            primary_score = -torch.abs(semantic_affinity - boundary.view(-1, 1))
            primary_score = primary_score.masked_fill(~candidate, float("-inf"))
            k = min(self.semantic_negative_k, int(primary_score.size(1)))
            primary_values, primary_indices = torch.topk(primary_score, k=k, dim=1)
            selected = torch.zeros_like(neg_mask)
            selected.scatter_(1, primary_indices, torch.isfinite(primary_values))
            selected &= candidate

            fallback = ~selected.any(dim=1) & neg_mask.any(dim=1)
            # Lowest CA affinity is the safest available fallback, including
            # rows without a same-class example in the current mini-batch.
            fallback_score = (-semantic_affinity).masked_fill(~neg_mask, float("-inf"))
            fallback_values, fallback_indices = torch.topk(fallback_score, k=k, dim=1)
            fallback_selected = torch.zeros_like(neg_mask)
            fallback_selected.scatter_(1, fallback_indices, torch.isfinite(fallback_values))
            selected = torch.where(fallback.view(-1, 1), fallback_selected, selected)
            selected &= neg_mask

            active = selected.any(dim=1)
            if active.any():
                metrics[f"{prefix}_anchors"] = float(active.sum().cpu())
                metrics[f"{prefix}_selected_pairs"] = float(selected.sum().cpu())
                metrics[f"{prefix}_fallback_anchors"] = float(fallback.sum().cpu())
                metrics[f"{prefix}_positive_center"] = float(positive_center[active].mean().cpu())
                metrics[f"{prefix}_positive_std"] = float(positive_std[active].mean().cpu())
                metrics[f"{prefix}_boundary"] = float(boundary[active].mean().cpu())
                metrics[f"{prefix}_affinity_mean"] = float(semantic_affinity[selected].mean().cpu())
        return selected, metrics

    def _contextual_quantile_band_mask(
        self,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Select negatives below an anchor-local positive-affinity quantile."""
        prefix = "contextual_infonce_quantile_consistent"
        with torch.no_grad():
            semantic_affinity = affinity.detach().float().clamp(0.0, 1.0)
            boundary = torch.zeros(
                semantic_affinity.size(0),
                dtype=semantic_affinity.dtype,
                device=semantic_affinity.device,
            )
            has_positive = pos_mask.any(dim=1)
            for row in torch.nonzero(has_positive, as_tuple=False).flatten().tolist():
                boundary[row] = torch.quantile(
                    semantic_affinity[row][pos_mask[row]],
                    self.semantic_positive_quantile,
                )
            boundary = (boundary - self.semantic_negative_min_gap).clamp(0.0, 1.0)
            lower = boundary.view(-1, 1) - self.semantic_negative_bandwidth
            candidate = (
                neg_mask
                & has_positive.view(-1, 1)
                & (semantic_affinity >= lower)
                & (semantic_affinity <= boundary.view(-1, 1))
            )
            score = (-torch.abs(semantic_affinity - boundary.view(-1, 1))).masked_fill(
                ~candidate,
                float("-inf"),
            )
            k = min(self.semantic_negative_k, int(score.size(1)))
            values, indices = torch.topk(score, k=k, dim=1)
            selected = torch.zeros_like(neg_mask)
            selected.scatter_(1, indices, torch.isfinite(values))
            selected &= candidate

            fallback = ~selected.any(dim=1) & neg_mask.any(dim=1)
            fallback_score = (-semantic_affinity).masked_fill(~neg_mask, float("-inf"))
            fallback_values, fallback_indices = torch.topk(fallback_score, k=k, dim=1)
            fallback_selected = torch.zeros_like(neg_mask)
            fallback_selected.scatter_(1, fallback_indices, torch.isfinite(fallback_values))
            selected = torch.where(fallback.view(-1, 1), fallback_selected, selected)
            selected &= neg_mask

            active = selected.any(dim=1)
            metrics = {
                f"{prefix}_anchors": float(active.sum().cpu()),
                f"{prefix}_selected_pairs": float(selected.sum().cpu()),
                f"{prefix}_fallback_anchors": float(fallback.sum().cpu()),
                f"{prefix}_boundary": 0.0,
                f"{prefix}_affinity_mean": 0.0,
            }
            if active.any():
                metrics[f"{prefix}_boundary"] = float(boundary[active].mean().cpu())
                metrics[f"{prefix}_affinity_mean"] = float(semantic_affinity[selected].mean().cpu())
        return selected, metrics

    def _contextual_curriculum_band_mask(
        self,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Move from CA-reliable to CA-semihard negatives over training.

        Early epochs prefer low-affinity negatives that are unlikely to be
        semantic false negatives. Later epochs increasingly prefer negatives
        close to the anchor's positive-context center, while never sampling
        above the configured upper semantic boundary when a safe candidate is
        available. The schedule is semantic-only and independent of the GNN
        representation being optimized.
        """
        prefix = "contextual_infonce_curriculum_band"
        metrics = {
            f"{prefix}_anchors": 0.0,
            f"{prefix}_selected_pairs": 0.0,
            f"{prefix}_fallback_anchors": 0.0,
            f"{prefix}_hard_mix": 0.0,
            f"{prefix}_affinity_mean": 0.0,
        }
        with torch.no_grad():
            semantic_affinity = affinity.detach().float().clamp(0.0, 1.0)
            pos_float = pos_mask.float()
            pos_count = pos_float.sum(dim=1, keepdim=True)
            positive_center = (semantic_affinity * pos_float).sum(dim=1, keepdim=True)
            positive_center = positive_center / pos_count.clamp_min(1.0)
            upper = positive_center + self.semantic_negative_max_overshoot
            safe_candidate = neg_mask & (pos_count > 0) & (semantic_affinity <= upper)
            candidates = torch.where(
                safe_candidate.any(dim=1, keepdim=True),
                safe_candidate,
                neg_mask,
            )

            reliable_score = 1.0 - semantic_affinity
            hard_scale = max(self.semantic_negative_bandwidth, 1.0e-6)
            semihard_score = torch.exp(
                -torch.abs(semantic_affinity - positive_center) / hard_scale
            )
            progress = min(1.0, max(0.0, float(self.semantic_training_progress)))
            hard_mix = self.semantic_negative_mix * progress
            score = (1.0 - hard_mix) * reliable_score + hard_mix * semihard_score
            score = score.masked_fill(~candidates, float("-inf"))
            k = min(self.semantic_negative_k, int(score.size(1)))
            top_values, top_indices = torch.topk(score, k=k, dim=1)
            selected = torch.zeros_like(neg_mask)
            selected.scatter_(1, top_indices, torch.isfinite(top_values))
            selected &= candidates

            active = selected.any(dim=1)
            fallback = active & ~safe_candidate.any(dim=1)
            if active.any():
                metrics[f"{prefix}_anchors"] = float(active.sum().cpu())
                metrics[f"{prefix}_selected_pairs"] = float(selected.sum().cpu())
                metrics[f"{prefix}_fallback_anchors"] = float(fallback.sum().cpu())
                metrics[f"{prefix}_hard_mix"] = float(hard_mix)
                metrics[f"{prefix}_affinity_mean"] = float(semantic_affinity[selected].mean().cpu())
        return selected, metrics

    def _contextual_adaptive_sparse_importance(
        self,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Softly focus denominator mass on adaptive CA-semihard samples.

        Unlike hard denominator masking, every ordinary negative retains a
        nonzero floor. Selected semantic negatives receive the removed mass,
        and each anchor's average negative weight remains one. This makes the
        method a continuous, scale-preserving interpolation from ordinary
        CA-GNN InfoNCE to sparse semantic negative sampling.
        """
        prefix = "contextual_infonce_adaptive_sparse"
        selected, band_metrics = self._contextual_adaptive_band_mask(
            affinity,
            pos_mask,
            neg_mask,
        )
        with torch.no_grad():
            neg_count = neg_mask.sum(dim=1, keepdim=True).float()
            selected_count = selected.sum(dim=1, keepdim=True).float()
            focused = selected.float() * neg_count / selected_count.clamp_min(1.0)
            focused = torch.where(selected_count > 0, focused, neg_mask.float())
            importance = (1.0 - self.semantic_negative_mix) + self.semantic_negative_mix * focused
            importance = torch.where(neg_mask, importance.clamp_min(1.0e-6), torch.ones_like(importance))
            metrics = {
                f"{prefix}_pairs": float(neg_mask.sum().cpu()),
                f"{prefix}_selected_pairs": float(selected.sum().cpu()),
                f"{prefix}_weight_min": 0.0,
                f"{prefix}_weight_max": 0.0,
                f"{prefix}_fallback_anchors": band_metrics[
                    "contextual_infonce_adaptive_band_fallback_anchors"
                ],
            }
            if neg_mask.any():
                metrics[f"{prefix}_weight_min"] = float(importance[neg_mask].min().cpu())
                metrics[f"{prefix}_weight_max"] = float(importance[neg_mask].max().cpu())
        return importance, metrics

    def _contextual_lcb_sparse_importance(
        self,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Smooth, scale-preserving focus on LCB-safe semantic negatives."""
        prefix = "contextual_infonce_lcb_sparse"
        selected, band_metrics = self._contextual_lcb_band_mask(
            affinity,
            pos_mask,
            neg_mask,
        )
        with torch.no_grad():
            neg_count = neg_mask.sum(dim=1, keepdim=True).float()
            selected_count = selected.sum(dim=1, keepdim=True).float()
            focused = selected.float() * neg_count / selected_count.clamp_min(1.0)
            focused = torch.where(selected_count > 0, focused, neg_mask.float())
            importance = (1.0 - self.semantic_negative_mix) + self.semantic_negative_mix * focused
            importance = torch.where(
                neg_mask,
                importance.clamp_min(1.0e-6),
                torch.ones_like(importance),
            )
            metrics = {
                f"{prefix}_pairs": float(neg_mask.sum().cpu()),
                f"{prefix}_selected_pairs": float(selected.sum().cpu()),
                f"{prefix}_weight_min": 0.0,
                f"{prefix}_weight_max": 0.0,
                f"{prefix}_fallback_anchors": band_metrics[
                    "contextual_infonce_lcb_band_fallback_anchors"
                ],
            }
            if neg_mask.any():
                metrics[f"{prefix}_weight_min"] = float(importance[neg_mask].min().cpu())
                metrics[f"{prefix}_weight_max"] = float(importance[neg_mask].max().cpu())
        return importance, metrics

    def _contextual_lcb_kernel_importance(
        self,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Continuously weight negatives below a positive LCB boundary.

        Hard top-k selection can change discontinuously when CA affinities are
        close. This variant gives every safe negative a boundary-proximity
        kernel weight, suppresses negatives above the LCB with a configurable
        floor, and normalizes each row to preserve ordinary InfoNCE denominator
        mass. Rows without a safe candidate fall back to a smooth preference
        for low-affinity, reliable negatives.
        """
        prefix = "contextual_infonce_lcb_kernel_consistent"
        with torch.no_grad():
            semantic_affinity = affinity.detach().float().clamp(0.0, 1.0)
            pos_float = pos_mask.float()
            pos_count = pos_float.sum(dim=1, keepdim=True)
            positive_center = (semantic_affinity * pos_float).sum(dim=1, keepdim=True)
            positive_center = positive_center / pos_count.clamp_min(1.0)
            positive_var = (
                (semantic_affinity - positive_center).pow(2) * pos_float
            ).sum(dim=1, keepdim=True) / pos_count.clamp_min(1.0)
            positive_std = positive_var.clamp_min(0.0).sqrt()
            boundary = (
                positive_center
                - self.semantic_negative_std_scale * positive_std
                - self.semantic_negative_min_gap
            ).clamp(0.0, 1.0)
            safe = neg_mask & (pos_count > 0) & (semantic_affinity <= boundary)
            scale = max(self.semantic_negative_bandwidth, 1.0e-6)
            safe_kernel = torch.exp(-(boundary - semantic_affinity).clamp_min(0.0) / scale)
            safe_kernel = safe_kernel * safe.float()
            reliable_kernel = torch.exp(-semantic_affinity / scale) * neg_mask.float()
            has_safe = safe.any(dim=1, keepdim=True)
            kernel = torch.where(has_safe, safe_kernel, reliable_kernel)
            neg_count = neg_mask.sum(dim=1, keepdim=True).float()
            focused = kernel * neg_count / kernel.sum(dim=1, keepdim=True).clamp_min(1.0e-12)
            focused = torch.where(neg_count > 0, focused, torch.ones_like(focused))
            importance = (1.0 - self.semantic_negative_mix) + self.semantic_negative_mix * focused
            importance = torch.where(
                neg_mask,
                importance.clamp_min(1.0e-6),
                torch.ones_like(importance),
            )
            metrics = {
                f"{prefix}_pairs": float(neg_mask.sum().cpu()),
                f"{prefix}_safe_pairs": float(safe.sum().cpu()),
                f"{prefix}_fallback_anchors": float(
                    ((~has_safe.squeeze(1)) & neg_mask.any(dim=1)).sum().cpu()
                ),
                f"{prefix}_boundary": 0.0,
                f"{prefix}_weight_min": 0.0,
                f"{prefix}_weight_max": 0.0,
            }
            active = neg_mask.any(dim=1)
            if active.any():
                metrics[f"{prefix}_boundary"] = float(boundary[active].mean().cpu())
            if neg_mask.any():
                metrics[f"{prefix}_weight_min"] = float(importance[neg_mask].min().cpu())
                metrics[f"{prefix}_weight_max"] = float(importance[neg_mask].max().cpu())
        return importance, metrics

    def _contextual_semantic_triplet_loss(
        self,
        z: torch.Tensor,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Contrast positive context against CA-sampled semantic negatives."""
        prefix = "contextual_semantic_triplet"
        selected, band_metrics = self._contextual_adaptive_band_mask(
            affinity,
            pos_mask,
            neg_mask,
        )
        cosine = z @ z.t()
        pos_count = pos_mask.sum(dim=1).float()
        neg_count = selected.sum(dim=1).float()
        positive_similarity = (cosine * pos_mask.float()).sum(dim=1) / pos_count.clamp_min(1.0)
        negative_similarity = (cosine * selected.float()).sum(dim=1) / neg_count.clamp_min(1.0)
        usable = (pos_count > 0) & (neg_count > 0)
        if not usable.any():
            return zero, {
                f"{prefix}_anchors": 0.0,
                f"{prefix}_selected_pairs": 0.0,
                f"{prefix}_loss": 0.0,
            }
        per_anchor = F.relu(
            negative_similarity - positive_similarity + self.semantic_negative_temperature
        )
        loss = per_anchor[usable].mean()
        metrics = {
            f"{prefix}_anchors": float(usable.sum().detach().cpu()),
            f"{prefix}_selected_pairs": float(selected.sum().detach().cpu()),
            f"{prefix}_loss": float(loss.detach().cpu()),
            f"{prefix}_positive_similarity": float(positive_similarity[usable].mean().detach().cpu()),
            f"{prefix}_negative_similarity": float(negative_similarity[usable].mean().detach().cpu()),
            f"{prefix}_fallback_anchors": band_metrics[
                "contextual_infonce_adaptive_band_fallback_anchors"
            ],
        }
        return loss, metrics

    def _contextual_semantic_mixup_nce_loss(
        self,
        z: torch.Tensor,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
        zero: torch.Tensor,
        *,
        stop_gradient: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Create CA-semihard synthetic negatives for a binary InfoNCE term.

        Two negatives are selected only through the context-aware affinity and
        mixed in representation space.  The synthetic sample is contrasted
        against the anchor's positive center; no test labels, validation
        labels, or representation-based mining enter the sampler.
        """
        prefix = (
            "contextual_semantic_stopgrad_mixup_nce"
            if stop_gradient
            else "contextual_semantic_mixup_nce"
        )
        selected, band_metrics = self._contextual_adaptive_band_mask(
            affinity,
            pos_mask,
            neg_mask,
        )
        selected_count = selected.sum(dim=1)
        usable = (selected_count >= 2) & pos_mask.any(dim=1)
        if not usable.any():
            return zero, {
                f"{prefix}_anchors": 0.0,
                f"{prefix}_selected_pairs": float(selected.sum().detach().cpu()),
                f"{prefix}_loss": 0.0,
            }

        with torch.no_grad():
            semantic_affinity = affinity.detach().float().clamp(0.0, 1.0)
            ranked = semantic_affinity.masked_fill(~selected, float("-inf"))
            _, negative_indices = torch.topk(ranked, k=2, dim=1)
        first = z[negative_indices[:, 0]]
        second = z[negative_indices[:, 1]]
        synthetic_negative = F.normalize(0.5 * first + 0.5 * second, dim=-1)
        if stop_gradient:
            synthetic_negative = synthetic_negative.detach()
        negative_similarity = (z * synthetic_negative).sum(dim=1)
        cosine = z @ z.t()
        positive_count = pos_mask.sum(dim=1).float()
        positive_similarity = (
            (cosine * pos_mask.float()).sum(dim=1) / positive_count.clamp_min(1.0)
        )
        # This is binary InfoNCE: log(1 + exp((s_neg - s_pos) / tau)).
        per_anchor = F.softplus(
            (negative_similarity - positive_similarity) / self.semantic_negative_temperature
        )
        loss = per_anchor[usable].mean()
        metrics = {
            f"{prefix}_anchors": float(usable.sum().detach().cpu()),
            f"{prefix}_selected_pairs": float(selected.sum().detach().cpu()),
            f"{prefix}_loss": float(loss.detach().cpu()),
            f"{prefix}_positive_similarity": float(positive_similarity[usable].mean().detach().cpu()),
            f"{prefix}_negative_similarity": float(negative_similarity[usable].mean().detach().cpu()),
            f"{prefix}_fallback_anchors": band_metrics[
                "contextual_infonce_adaptive_band_fallback_anchors"
            ],
        }
        return loss, metrics

    def _contextual_semantic_bridge_mixup_nce_loss(
        self,
        z: torch.Tensor,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
        zero: torch.Tensor,
        *,
        stop_gradient: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Mix one LCB-semihard and one reliable semantic negative.

        The semihard endpoint is the closest CA negative below the positive
        lower-confidence bound. The reliable endpoint is the lowest-affinity
        remaining negative. Their bridge supplies a boundary-oriented
        synthetic negative without mixing two potentially ambiguous samples.
        """
        prefix = (
            "contextual_semantic_bridge_stopgrad_mixup_nce"
            if stop_gradient
            else "contextual_semantic_bridge_mixup_nce"
        )
        selected, band_metrics = self._contextual_lcb_band_mask(
            affinity,
            pos_mask,
            neg_mask,
        )
        with torch.no_grad():
            semantic_affinity = affinity.detach().float().clamp(0.0, 1.0)
            semihard_score = semantic_affinity.masked_fill(~selected, float("-inf"))
            semihard_value, semihard_index = semihard_score.max(dim=1)
            semihard_one_hot = F.one_hot(
                semihard_index,
                num_classes=int(z.size(0)),
            ).bool()
            reliable_candidates = neg_mask & ~semihard_one_hot
            reliable_score = (-semantic_affinity).masked_fill(
                ~reliable_candidates,
                float("-inf"),
            )
            reliable_value, reliable_index = reliable_score.max(dim=1)
            usable = (
                torch.isfinite(semihard_value)
                & torch.isfinite(reliable_value)
                & pos_mask.any(dim=1)
            )
        if not usable.any():
            return zero, {
                f"{prefix}_anchors": 0.0,
                f"{prefix}_selected_pairs": float(selected.sum().detach().cpu()),
                f"{prefix}_loss": 0.0,
            }

        semihard = z[semihard_index]
        reliable = z[reliable_index]
        alpha = self.semantic_bridge_alpha
        synthetic_negative = F.normalize(alpha * semihard + (1.0 - alpha) * reliable, dim=-1)
        if stop_gradient:
            synthetic_negative = synthetic_negative.detach()
        negative_similarity = (z * synthetic_negative).sum(dim=1)
        cosine = z @ z.t()
        positive_count = pos_mask.sum(dim=1).float()
        positive_similarity = (
            (cosine * pos_mask.float()).sum(dim=1) / positive_count.clamp_min(1.0)
        )
        per_anchor = F.softplus(
            (negative_similarity - positive_similarity) / self.semantic_negative_temperature
        )
        loss = per_anchor[usable].mean()
        metrics = {
            f"{prefix}_anchors": float(usable.sum().detach().cpu()),
            f"{prefix}_selected_pairs": float(selected.sum().detach().cpu()),
            f"{prefix}_loss": float(loss.detach().cpu()),
            f"{prefix}_positive_similarity": float(positive_similarity[usable].mean().detach().cpu()),
            f"{prefix}_negative_similarity": float(negative_similarity[usable].mean().detach().cpu()),
            f"{prefix}_semihard_affinity": float(
                semantic_affinity[torch.arange(z.size(0), device=z.device), semihard_index][usable]
                .mean()
                .cpu()
            ),
            f"{prefix}_reliable_affinity": float(
                semantic_affinity[torch.arange(z.size(0), device=z.device), reliable_index][usable]
                .mean()
                .cpu()
            ),
            f"{prefix}_fallback_anchors": band_metrics[
                "contextual_infonce_lcb_band_fallback_anchors"
            ],
        }
        return loss, metrics

    def _contextual_semantic_logit_ranking_loss(
        self,
        class_logits: torch.Tensor,
        y: torch.Tensor,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Rank the anchor's correct-class logit above CA-selected negatives.

        For anchor ``i`` and a semantic negative ``j``, the comparison is
        between ``logit[i, y_i]`` and ``logit[j, y_i]``.  Thus the sampler is
        entirely context-aware, while its gradient reaches the classifier
        boundary directly instead of only acting through the projection head.
        """
        prefix = "contextual_semantic_logit_ranking"
        selected, band_metrics = self._contextual_adaptive_band_mask(
            affinity,
            pos_mask,
            neg_mask,
        )
        selected_count = selected.sum(dim=1).float()
        usable = selected_count > 0
        if not usable.any():
            return zero, {
                f"{prefix}_anchors": 0.0,
                f"{prefix}_selected_pairs": 0.0,
                f"{prefix}_loss": 0.0,
            }

        anchor_score = class_logits.gather(1, y.view(-1, 1)).squeeze(1)
        # [i, j] is example j's score for anchor i's ground-truth class.
        negative_for_anchor_class = class_logits[:, y].t()
        violation = (
            negative_for_anchor_class
            - anchor_score.view(-1, 1)
            + self.semantic_logit_margin
        ) / self.semantic_negative_temperature
        pair_loss = F.softplus(violation)
        per_anchor = (pair_loss * selected.float()).sum(dim=1) / selected_count.clamp_min(1.0)
        loss = per_anchor[usable].mean()
        with torch.no_grad():
            selected_margin = (
                anchor_score.view(-1, 1) - negative_for_anchor_class
            )[selected]
        metrics = {
            f"{prefix}_anchors": float(usable.sum().detach().cpu()),
            f"{prefix}_selected_pairs": float(selected.sum().detach().cpu()),
            f"{prefix}_loss": float(loss.detach().cpu()),
            f"{prefix}_mean_margin": float(selected_margin.mean().detach().cpu()),
            f"{prefix}_fallback_anchors": band_metrics[
                "contextual_infonce_adaptive_band_fallback_anchors"
            ],
        }
        return loss, metrics

    def _contextual_semantic_class_margin_loss(
        self,
        class_logits: torch.Tensor,
        y: torch.Tensor,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Turn CA-selected graph negatives into anchor-specific class margins.

        The selected negative labels are aggregated only within the training
        batch.  Their normalized class histogram raises the corresponding
        competing logits before cross entropy, so the auxiliary gradient is
        concentrated on semantically confusable negative classes.
        """
        prefix = "contextual_semantic_class_margin"
        selected, band_metrics = self._contextual_adaptive_band_mask(
            affinity,
            pos_mask,
            neg_mask,
        )
        selected_count = selected.sum(dim=1).float()
        usable = selected_count > 0
        if not usable.any():
            return zero, {
                f"{prefix}_anchors": 0.0,
                f"{prefix}_selected_pairs": 0.0,
                f"{prefix}_loss": 0.0,
            }

        one_hot_labels = F.one_hot(y, num_classes=class_logits.size(1)).float()
        negative_class_weight = selected.float() @ one_hot_labels
        negative_class_weight = negative_class_weight / selected_count.view(-1, 1).clamp_min(1.0)
        negative_class_weight.scatter_(1, y.view(-1, 1), 0.0)
        margin_logits = class_logits + self.semantic_logit_margin * negative_class_weight
        margin_ce = F.cross_entropy(margin_logits, y, reduction="none")
        base_ce = F.cross_entropy(class_logits, y, reduction="none")
        # Subtracting ordinary CE isolates the semantic class-margin term; the
        # main training objective already contains the unmodified CE.
        per_anchor = margin_ce - base_ce
        loss = per_anchor[usable].mean()
        metrics = {
            f"{prefix}_anchors": float(usable.sum().detach().cpu()),
            f"{prefix}_selected_pairs": float(selected.sum().detach().cpu()),
            f"{prefix}_loss": float(loss.detach().cpu()),
            f"{prefix}_active_classes": float(
                (negative_class_weight[usable] > 0).sum(dim=1).float().mean().detach().cpu()
            ),
            f"{prefix}_fallback_anchors": band_metrics[
                "contextual_infonce_adaptive_band_fallback_anchors"
            ],
        }
        return loss, metrics

    def _contextual_semantic_adaptive_margin_loss(
        self,
        z: torch.Tensor,
        affinity: torch.Tensor,
        neg_mask: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Contrast CA-stratified negatives with affinity-adaptive margins.

        Each anchor contributes both context-similar and context-reliable
        negatives.  Similar negatives are allowed to approach cosine zero,
        while low-affinity negatives receive a more negative target margin.
        This replaces the brittle single margin with a semantic continuum.
        """
        prefix = "contextual_semantic_adaptive_margin"
        with torch.no_grad():
            semantic_affinity = affinity.detach().float().clamp(0.0, 1.0)
            per_side = max(1, self.semantic_negative_k // 2)
            k = min(per_side, int(semantic_affinity.size(1)))
            high_score = semantic_affinity.masked_fill(~neg_mask, float("-inf"))
            low_score = (-semantic_affinity).masked_fill(~neg_mask, float("-inf"))
            high_values, high_indices = torch.topk(high_score, k=k, dim=1)
            low_values, low_indices = torch.topk(low_score, k=k, dim=1)
            selected = torch.zeros_like(neg_mask)
            selected.scatter_(1, high_indices, torch.isfinite(high_values))
            selected.scatter_(1, low_indices, torch.isfinite(low_values))
            selected &= neg_mask
            target_margin = -self.semantic_negative_bandwidth * (1.0 - semantic_affinity)

        if not selected.any():
            return zero, {
                f"{prefix}_anchors": 0.0,
                f"{prefix}_selected_pairs": 0.0,
                f"{prefix}_loss": 0.0,
            }
        cosine = z @ z.t()
        violation = F.relu(cosine - target_margin).pow(2)
        loss = violation[selected].mean()
        active = selected.any(dim=1)
        metrics = {
            f"{prefix}_anchors": float(active.sum().detach().cpu()),
            f"{prefix}_selected_pairs": float(selected.sum().detach().cpu()),
            f"{prefix}_loss": float(loss.detach().cpu()),
            f"{prefix}_affinity_mean": float(semantic_affinity[selected].mean().cpu()),
            f"{prefix}_target_margin_mean": float(target_margin[selected].mean().cpu()),
        }
        return loss, metrics

    def _contextual_positive_strata_importance(
        self,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Reweight all negatives by CA strata relative to positive context."""
        prefix = "contextual_infonce_positive_strata"
        metrics = {
            f"{prefix}_pairs": 0.0,
            f"{prefix}_easy_weight": 0.0,
            f"{prefix}_semihard_weight": 0.0,
            f"{prefix}_ambiguous_weight": 0.0,
            f"{prefix}_positive_center": 0.0,
        }
        with torch.no_grad():
            semantic_affinity = affinity.detach().float().clamp(0.0, 1.0)
            pos_count = pos_mask.sum(dim=1, keepdim=True)
            positive_center = (semantic_affinity * pos_mask.float()).sum(dim=1, keepdim=True)
            positive_center = positive_center / pos_count.float().clamp_min(1.0)
            easy = neg_mask & (semantic_affinity < positive_center - self.semantic_negative_bandwidth)
            ambiguous = neg_mask & (semantic_affinity > positive_center + self.semantic_negative_max_overshoot)
            semihard = neg_mask & ~easy & ~ambiguous
            # Rows without a positive context retain uniform weights.
            has_positive = pos_count > 0
            easy &= has_positive
            semihard &= has_positive
            ambiguous &= has_positive

            neg_count = neg_mask.sum(dim=1, keepdim=True).float()
            stratified = torch.zeros_like(semantic_affinity)
            for mask, mass in ((easy, 0.2), (semihard, 0.7), (ambiguous, 0.1)):
                bin_count = mask.sum(dim=1, keepdim=True).float()
                bin_weight = mass * neg_count / bin_count.clamp_min(1.0)
                stratified = torch.where(mask, bin_weight.expand_as(stratified), stratified)
            row_mean = stratified.sum(dim=1, keepdim=True) / neg_count.clamp_min(1.0)
            normalized = stratified / row_mean.clamp_min(1.0e-12)
            normalized = torch.where(has_positive, normalized, torch.ones_like(normalized))
            normalized = torch.where(neg_mask, normalized, torch.ones_like(normalized))
            importance = (1.0 - self.semantic_negative_mix) + self.semantic_negative_mix * normalized
            importance = torch.where(neg_mask, importance.clamp_min(1.0e-6), torch.ones_like(importance))
            if neg_mask.any():
                metrics[f"{prefix}_pairs"] = float(neg_mask.sum().cpu())
                active = has_positive.squeeze(1)
                if active.any():
                    metrics[f"{prefix}_positive_center"] = float(positive_center[active].mean().cpu())
                for name, mask in (("easy", easy), ("semihard", semihard), ("ambiguous", ambiguous)):
                    if mask.any():
                        metrics[f"{prefix}_{name}_weight"] = float(importance[mask].mean().cpu())
        return importance, metrics

    def _contextual_false_negative_importance(
        self,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Continuously suppress CA-ambiguous negatives above positive context."""
        prefix = "contextual_infonce_false_negative_suppression"
        metrics = {
            f"{prefix}_pairs": 0.0,
            f"{prefix}_ambiguous_probability": 0.0,
            f"{prefix}_weight_mean": 0.0,
            f"{prefix}_weight_min": 0.0,
            f"{prefix}_positive_center": 0.0,
        }
        with torch.no_grad():
            semantic_affinity = affinity.detach().float().clamp(0.0, 1.0)
            pos_count = pos_mask.sum(dim=1, keepdim=True)
            positive_center = (semantic_affinity * pos_mask.float()).sum(dim=1, keepdim=True)
            positive_center = positive_center / pos_count.float().clamp_min(1.0)
            boundary = positive_center + self.semantic_negative_max_overshoot
            ambiguous_probability = torch.sigmoid(
                (semantic_affinity - boundary) / self.semantic_negative_temperature
            )
            raw = 1.0 - self.semantic_negative_mix * ambiguous_probability
            raw = torch.where(pos_count > 0, raw, torch.ones_like(raw))
            raw = torch.where(neg_mask, raw.clamp_min(1.0e-6), torch.ones_like(raw))
            neg_count = neg_mask.sum(dim=1, keepdim=True).float()
            row_mean = (raw * neg_mask.float()).sum(dim=1, keepdim=True) / neg_count.clamp_min(1.0)
            normalized = torch.where(neg_mask, raw / row_mean.clamp_min(1.0e-12), torch.ones_like(raw))
            if neg_mask.any():
                metrics[f"{prefix}_pairs"] = float(neg_mask.sum().cpu())
                metrics[f"{prefix}_ambiguous_probability"] = float(ambiguous_probability[neg_mask].mean().cpu())
                metrics[f"{prefix}_weight_mean"] = float(normalized[neg_mask].mean().cpu())
                metrics[f"{prefix}_weight_min"] = float(normalized[neg_mask].min().cpu())
                active = pos_count.squeeze(1) > 0
                if active.any():
                    metrics[f"{prefix}_positive_center"] = float(positive_center[active].mean().cpu())
        return normalized, metrics

    def _contextual_density_ratio_importance(
        self,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Weight negatives by CA true-negative probability and semantic hardness.

        The anchor's positive CA-affinity distribution supplies a local density
        scale. Cross-class pairs above that distribution are probable semantic
        false negatives and receive little mass; pairs near but below the
        positive center are semantically hard and receive more mass. The
        row-normalized weights preserve the ordinary denominator scale.
        """
        prefix = "contextual_infonce_density_ratio"
        metrics = {
            f"{prefix}_pairs": 0.0,
            f"{prefix}_true_negative_probability": 0.0,
            f"{prefix}_semantic_hardness": 0.0,
            f"{prefix}_weight_min": 0.0,
            f"{prefix}_weight_max": 0.0,
            f"{prefix}_positive_std": 0.0,
        }
        with torch.no_grad():
            semantic_affinity = affinity.detach().float().clamp(0.0, 1.0)
            pos_float = pos_mask.float()
            pos_count = pos_float.sum(dim=1, keepdim=True)
            positive_center = (semantic_affinity * pos_float).sum(dim=1, keepdim=True)
            positive_center = positive_center / pos_count.clamp_min(1.0)
            positive_var = (
                (semantic_affinity - positive_center).pow(2) * pos_float
            ).sum(dim=1, keepdim=True)
            positive_var = positive_var / pos_count.clamp_min(1.0)
            positive_std = positive_var.clamp_min(0.0).sqrt()

            density_scale = (positive_std + self.semantic_negative_temperature).clamp_min(1.0e-6)
            boundary = positive_center + self.semantic_negative_max_overshoot
            true_negative_probability = torch.sigmoid(
                (boundary - semantic_affinity) / density_scale
            )
            hardness_scale = max(self.semantic_negative_bandwidth, 1.0e-6)
            semantic_hardness = torch.exp(
                -torch.abs(semantic_affinity - positive_center) / hardness_scale
            )
            score = true_negative_probability * (0.25 + 0.75 * semantic_hardness)
            score = torch.where(pos_count > 0, score, torch.ones_like(score))
            score = score * neg_mask.float()
            neg_count = neg_mask.sum(dim=1, keepdim=True).float()
            row_mean = score.sum(dim=1, keepdim=True) / neg_count.clamp_min(1.0)
            normalized = score / row_mean.clamp_min(1.0e-12)
            normalized = torch.where(row_mean > 1.0e-12, normalized, torch.ones_like(normalized))
            importance = (1.0 - self.semantic_negative_mix) + self.semantic_negative_mix * normalized
            importance = torch.where(neg_mask, importance.clamp_min(1.0e-6), torch.ones_like(importance))

            if neg_mask.any():
                metrics[f"{prefix}_pairs"] = float(neg_mask.sum().cpu())
                metrics[f"{prefix}_true_negative_probability"] = float(
                    true_negative_probability[neg_mask].mean().cpu()
                )
                metrics[f"{prefix}_semantic_hardness"] = float(semantic_hardness[neg_mask].mean().cpu())
                metrics[f"{prefix}_weight_min"] = float(importance[neg_mask].min().cpu())
                metrics[f"{prefix}_weight_max"] = float(importance[neg_mask].max().cpu())
                active = pos_count.squeeze(1) > 0
                if active.any():
                    metrics[f"{prefix}_positive_std"] = float(positive_std[active].mean().cpu())
        return importance, metrics

    def _contextual_debiased_ratio_importance(
        self,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Debias the denominator with a CA-estimated true-negative ratio.

        The normalized density-ratio variant redistributes a fixed amount of
        denominator mass.  That is useful for mining, but it compensates for
        suppressed semantic false negatives by upweighting other negatives.
        Here the CA true-negative probability is left unnormalized, so an
        anchor with many context-ambiguous negatives receives a genuinely
        smaller negative denominator.  A semantic-hardness term still prefers
        informative negatives just below the anchor's positive-context center.
        ``semantic_negative_mix=0`` is exactly the ordinary CA-GNN InfoNCE
        denominator, making this a continuous and auditable ablation.
        """
        prefix = "contextual_infonce_debiased_ratio"
        metrics = {
            f"{prefix}_pairs": 0.0,
            f"{prefix}_true_negative_probability": 0.0,
            f"{prefix}_semantic_hardness": 0.0,
            f"{prefix}_weight_mean": 0.0,
            f"{prefix}_weight_min": 0.0,
            f"{prefix}_weight_max": 0.0,
        }
        with torch.no_grad():
            semantic_affinity = affinity.detach().float().clamp(0.0, 1.0)
            pos_float = pos_mask.float()
            pos_count = pos_float.sum(dim=1, keepdim=True)
            positive_center = (semantic_affinity * pos_float).sum(dim=1, keepdim=True)
            positive_center = positive_center / pos_count.clamp_min(1.0)
            positive_var = (
                (semantic_affinity - positive_center).pow(2) * pos_float
            ).sum(dim=1, keepdim=True)
            positive_var = positive_var / pos_count.clamp_min(1.0)
            positive_std = positive_var.clamp_min(0.0).sqrt()

            density_scale = (positive_std + self.semantic_negative_temperature).clamp_min(1.0e-6)
            boundary = positive_center + self.semantic_negative_max_overshoot
            true_negative_probability = torch.sigmoid(
                (boundary - semantic_affinity) / density_scale
            )
            hardness_scale = max(self.semantic_negative_bandwidth, 1.0e-6)
            semantic_hardness = torch.exp(
                -torch.abs(semantic_affinity - positive_center) / hardness_scale
            )
            semantic_ratio = true_negative_probability * (0.25 + 0.75 * semantic_hardness)
            semantic_ratio = torch.where(pos_count > 0, semantic_ratio, torch.ones_like(semantic_ratio))
            importance = (1.0 - self.semantic_negative_mix) + self.semantic_negative_mix * semantic_ratio
            importance = torch.where(
                neg_mask,
                importance.clamp_min(1.0e-6),
                torch.ones_like(importance),
            )

            if neg_mask.any():
                metrics[f"{prefix}_pairs"] = float(neg_mask.sum().cpu())
                metrics[f"{prefix}_true_negative_probability"] = float(
                    true_negative_probability[neg_mask].mean().cpu()
                )
                metrics[f"{prefix}_semantic_hardness"] = float(
                    semantic_hardness[neg_mask].mean().cpu()
                )
                metrics[f"{prefix}_weight_mean"] = float(importance[neg_mask].mean().cpu())
                metrics[f"{prefix}_weight_min"] = float(importance[neg_mask].min().cpu())
                metrics[f"{prefix}_weight_max"] = float(importance[neg_mask].max().cpu())
        return importance, metrics

    def _contextual_consistent_debiased_importance(
        self,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Apply the debiased CA ratio consistently to every repulsive term."""
        importance, source_metrics = self._contextual_debiased_ratio_importance(
            affinity,
            pos_mask,
            neg_mask,
        )
        source_prefix = "contextual_infonce_debiased_ratio"
        target_prefix = "contextual_infonce_consistent_debiased"
        metrics = {
            name.replace(source_prefix, target_prefix, 1): value
            for name, value in source_metrics.items()
        }
        return importance, metrics

    def _contextual_progcl_importance(
        self,
        z: torch.Tensor,
        affinity: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
        *,
        relative: bool,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """CA-semantic adaptation of ProGCL's probability-times-hardness weight."""
        suffix = "relative" if relative else "absolute"
        prefix = f"contextual_progcl_{suffix}_weight"
        metrics = {
            f"{prefix}_pairs": 0.0,
            f"{prefix}_true_probability": 0.0,
            f"{prefix}_hardness": 0.0,
            f"{prefix}_weight_mean": 0.0,
            f"{prefix}_weight_max": 0.0,
        }
        with torch.no_grad():
            semantic_affinity = affinity.detach().float().clamp(0.0, 1.0)
            if relative:
                pos_count = pos_mask.sum(dim=1, keepdim=True)
                positive_center = (semantic_affinity * pos_mask.float()).sum(dim=1, keepdim=True)
                positive_center = positive_center / pos_count.float().clamp_min(1.0)
                true_probability = torch.sigmoid(
                    (positive_center + self.semantic_negative_max_overshoot - semantic_affinity)
                    / self.semantic_negative_temperature
                )
                true_probability = torch.where(
                    pos_count > 0,
                    true_probability,
                    1.0 - semantic_affinity,
                )
            else:
                true_probability = 1.0 - semantic_affinity
            hardness = ((z.detach() @ z.detach().t()) + 1.0) * 0.5
            hardness = hardness.clamp(0.0, 1.0)
            score = true_probability * hardness * neg_mask.float()
            neg_count = neg_mask.sum(dim=1, keepdim=True).float()
            row_mean = score.sum(dim=1, keepdim=True) / neg_count.clamp_min(1.0)
            normalized = score / row_mean.clamp_min(1.0e-12)
            has_mass = row_mean > 1.0e-12
            normalized = torch.where(has_mass, normalized, torch.ones_like(normalized))
            normalized = torch.where(neg_mask, normalized.clamp_min(1.0e-6), torch.ones_like(normalized))
            importance = (1.0 - self.semantic_negative_mix) + self.semantic_negative_mix * normalized
            importance = torch.where(neg_mask, importance.clamp_min(1.0e-6), torch.ones_like(importance))
            if neg_mask.any():
                metrics[f"{prefix}_pairs"] = float(neg_mask.sum().cpu())
                metrics[f"{prefix}_true_probability"] = float(true_probability[neg_mask].mean().cpu())
                metrics[f"{prefix}_hardness"] = float(hardness[neg_mask].mean().cpu())
                metrics[f"{prefix}_weight_mean"] = float(importance[neg_mask].mean().cpu())
                metrics[f"{prefix}_weight_max"] = float(importance[neg_mask].max().cpu())
        return importance, metrics

    def _contextual_infonce_importance(
        self,
        affinity: torch.Tensor,
        neg_mask: torch.Tensor,
        *,
        bandpass: bool,
        reliable: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Return normalized CA-semantic importance weights for negatives."""
        if reliable:
            prefix = "contextual_infonce_reliable_importance"
        elif bandpass:
            prefix = "contextual_infonce_bandpass_importance"
        else:
            prefix = "contextual_infonce_importance"
        metrics = {
            f"{prefix}_pairs": 0.0,
            f"{prefix}_weight_mean": 0.0,
            f"{prefix}_weight_max": 0.0,
            f"{prefix}_affinity_mean": 0.0,
        }
        with torch.no_grad():
            semantic_affinity = affinity.detach().float().clamp(0.0, 1.0)
            if reliable:
                score = 1.0 - semantic_affinity
            elif bandpass:
                score = semantic_affinity * (1.0 - semantic_affinity)
            else:
                score = semantic_affinity
            score = (score / self.semantic_negative_temperature).masked_fill(~neg_mask, -1.0e9)
            probability = torch.softmax(score, dim=1) * neg_mask.float()
            neg_count = neg_mask.sum(dim=1, keepdim=True).float()
            normalized = probability * neg_count
            importance = (1.0 - self.semantic_negative_mix) + self.semantic_negative_mix * normalized
            importance = torch.where(neg_mask, importance.clamp_min(1.0e-6), torch.ones_like(importance))
            if neg_mask.any():
                metrics[f"{prefix}_pairs"] = float(neg_mask.sum().cpu())
                metrics[f"{prefix}_weight_mean"] = float(importance[neg_mask].mean().cpu())
                metrics[f"{prefix}_weight_max"] = float(importance[neg_mask].max().cpu())
                metrics[f"{prefix}_affinity_mean"] = float(semantic_affinity[neg_mask].mean().cpu())
        return importance, metrics

    def _contextual_stratified_kind(self) -> str | None:
        if "contextual_infonce_stratified_reliable" in self.negative_schemes:
            return "reliable"
        if "contextual_infonce_stratified_bandpass" in self.negative_schemes:
            return "bandpass"
        if "contextual_infonce_stratified_hard" in self.negative_schemes:
            return "hard"
        return None

    def _contextual_infonce_stratified_importance(
        self,
        affinity: torch.Tensor,
        neg_mask: torch.Tensor,
        *,
        kind: str,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Allocate stable denominator mass across CA-affinity rank strata."""
        prefix = f"contextual_infonce_stratified_{kind}"
        metrics = {
            f"{prefix}_pairs": 0.0,
            f"{prefix}_low_weight": 0.0,
            f"{prefix}_middle_weight": 0.0,
            f"{prefix}_high_weight": 0.0,
        }
        with torch.no_grad():
            semantic_affinity = affinity.detach().float().clamp(0.0, 1.0)
            neg_count = neg_mask.sum(dim=1, keepdim=True)
            sortable = semantic_affinity.masked_fill(~neg_mask, float("inf"))
            order = torch.argsort(sortable, dim=1, descending=False)
            positions = torch.empty_like(order)
            ordinal = torch.arange(order.size(1), device=order.device).view(1, -1).expand_as(order)
            positions.scatter_(1, order, ordinal)
            fraction = (positions.float() + 0.5) / neg_count.float().clamp_min(1.0)
            low = neg_mask & (fraction < (1.0 / 3.0))
            middle = neg_mask & (fraction >= (1.0 / 3.0)) & (fraction < (2.0 / 3.0))
            high = neg_mask & (fraction >= (2.0 / 3.0))
            if kind == "reliable":
                target_mass = (0.5, 0.3, 0.2)
            elif kind == "bandpass":
                target_mass = (0.2, 0.6, 0.2)
            else:
                target_mass = (0.2, 0.3, 0.5)

            stratified = torch.zeros_like(semantic_affinity)
            for mask, mass in zip((low, middle, high), target_mass):
                bin_count = mask.sum(dim=1, keepdim=True).float()
                bin_weight = mass * neg_count.float() / bin_count.clamp_min(1.0)
                stratified = torch.where(mask, bin_weight.expand_as(stratified), stratified)
            # Rows with an empty stratum are renormalized so the average
            # negative weight remains exactly one and loss scale stays fixed.
            row_mean = stratified.sum(dim=1, keepdim=True) / neg_count.float().clamp_min(1.0)
            stratified = torch.where(
                neg_mask,
                stratified / row_mean.clamp_min(1.0e-12),
                torch.ones_like(stratified),
            )
            importance = (1.0 - self.semantic_negative_mix) + self.semantic_negative_mix * stratified
            importance = torch.where(neg_mask, importance.clamp_min(1.0e-6), torch.ones_like(importance))
            if neg_mask.any():
                metrics[f"{prefix}_pairs"] = float(neg_mask.sum().cpu())
                for name, mask in (("low", low), ("middle", middle), ("high", high)):
                    if mask.any():
                        metrics[f"{prefix}_{name}_weight"] = float(importance[mask].mean().cpu())
        return importance, metrics

    def _contextual_memory_kind(self) -> str | None:
        if "contextual_memory_reliable" in self.negative_schemes:
            return "reliable"
        if "contextual_memory_bandpass" in self.negative_schemes:
            return "bandpass"
        if "contextual_memory_topk" in self.negative_schemes:
            return "topk"
        return None

    def _contextual_memory_logsumexp(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        ids: torch.Tensor,
        semantic_affinity: torch.Tensor,
        batch_negative_count: torch.Tensor,
        *,
        pair_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Add CA-sampled out-of-batch negatives from a fold-local memory bank.

        Sampling is driven only by context-aware graph affinity. Current
        representation cosine is used after selection to form InfoNCE logits,
        so it cannot alter which memory entries are sampled.
        """
        kind = self._contextual_memory_kind()
        prefix = f"contextual_memory_{kind}" if kind is not None else "contextual_memory"
        metrics = {
            f"{prefix}_anchors": 0.0,
            f"{prefix}_selected_pairs": 0.0,
            f"{prefix}_affinity_mean": 0.0,
            f"{prefix}_seen": 0.0,
        }
        empty = torch.full((z.size(0),), float("-inf"), dtype=z.dtype, device=z.device)
        if kind is None or self.semantic_negative_mix <= 0.0:
            return empty, metrics
        if self.semantic_negative_memory.size(1) != z.size(1):
            return empty, metrics

        with torch.no_grad():
            memory_labels = self.semantic_negative_memory_labels
            seen = memory_labels >= 0
            metrics[f"{prefix}_seen"] = float(seen.sum().cpu())
            if not seen.any():
                return empty, metrics
            candidate = seen.view(1, -1) & (memory_labels.view(1, -1) != y.view(-1, 1))
            # Entries matching current IDs are stale keys from the previous
            # optimizer visit (normally the previous epoch), not the live
            # embeddings in ``z``. Keeping them follows the usual memory-bank
            # construction and also makes the method meaningful when an entire
            # small training fold fits in one batch.
            if pair_valid is not None:
                candidate &= pair_valid.bool()
            if not candidate.any():
                return empty, metrics

            affinity = semantic_affinity.detach().float().clamp(0.0, 1.0)
            if kind == "reliable":
                score = 1.0 - affinity
            elif kind == "bandpass":
                score = affinity * (1.0 - affinity)
            else:
                score = affinity
            score = score.masked_fill(~candidate, float("-inf"))
            k = min(self.semantic_negative_k, int(score.size(1)))
            top_values, top_indices = torch.topk(score, k=k, dim=1)
            selected = torch.zeros_like(candidate)
            selected.scatter_(1, top_indices, torch.isfinite(top_values))
            selected &= candidate
            selected_count = selected.sum(dim=1)
            active = selected_count > 0
            if not active.any():
                return empty, metrics
            metrics[f"{prefix}_anchors"] = float(active.sum().cpu())
            metrics[f"{prefix}_selected_pairs"] = float(selected.sum().cpu())
            metrics[f"{prefix}_affinity_mean"] = float(affinity[selected].mean().cpu())

        # Clone the keys used by this forward pass. The live memory is updated
        # before ``loss.backward()``, and sharing its version counter would make
        # autograd reject the otherwise detached matrix multiplication.
        memory_keys = self.semantic_negative_memory.detach().clone()
        memory_logits = (z @ memory_keys.t()) / self.tau
        # Give the sampled bank a controlled fraction of the in-batch negative
        # mass, independent of dataset size and the number of queue entries.
        scale = self.semantic_negative_mix * batch_negative_count.float()
        scale = scale / selected_count.to(dtype=z.dtype).clamp_min(1.0)
        scaled_logits = memory_logits + torch.log(scale.clamp_min(1.0e-12)).view(-1, 1)
        scaled_logits = scaled_logits.masked_fill(~selected, float("-inf"))
        memory_lse = torch.logsumexp(scaled_logits, dim=1)
        memory_lse = torch.where(active, memory_lse, empty)
        return memory_lse, metrics

    @torch.no_grad()
    def _update_contextual_memory(self, z: torch.Tensor, y: torch.Tensor, ids: torch.Tensor) -> None:
        """Store only embeddings and labels actually seen in the train fold."""
        if not self.training or self._contextual_memory_kind() is None:
            return
        if self.semantic_negative_memory.size(1) != z.size(1):
            self.semantic_negative_memory = torch.zeros(
                (self.semantic_negative_memory_labels.numel(), z.size(1)),
                dtype=z.dtype,
                device=z.device,
            )
        self.semantic_negative_memory[ids] = z.detach()
        self.semantic_negative_memory_labels[ids] = y.detach().long()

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

    def _positive_prototype_compactness_loss(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        metrics = {
            "positive_prototype_compactness": 0.0,
            "positive_prototype_compactness_classes": 0.0,
        }
        labels = y.view(-1).long()
        classes = torch.unique(labels)
        if int(classes.numel()) < 1:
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
        if not prototypes:
            return zero, metrics

        proto = torch.stack(prototypes, dim=0)
        own_proto = proto[target]
        loss = (1.0 - (z * own_proto).sum(dim=-1)).mean()
        metrics["positive_prototype_compactness"] = float(loss.detach().cpu())
        metrics["positive_prototype_compactness_classes"] = float(len(prototypes))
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

    def _contextual_negative_prototype_nce_loss(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
        hard_pair_weights: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Contrast each anchor with CA-weighted prototypes of negative classes."""
        metrics = {
            "contextual_negative_prototype_nce": 0.0,
            "contextual_negative_prototype_nce_anchors": 0.0,
            "contextual_negative_prototype_nce_prototypes": 0.0,
            "contextual_negative_prototype_nce_semantic_mass": 0.0,
        }
        labels = y.view(-1).long()
        classes = torch.unique(labels)
        if int(classes.numel()) < 2:
            return zero, metrics

        semantic = hard_pair_weights.detach().float().clamp(min=0.0) * neg_mask.float()
        losses: list[torch.Tensor] = []
        prototype_count = 0
        semantic_mass = 0.0
        for anchor_idx in range(int(z.size(0))):
            positives = pos_mask[anchor_idx]
            if not positives.any():
                continue
            positive_proto = F.normalize(z[positives].mean(dim=0), dim=0)
            prototypes = [positive_proto]
            anchor_label = labels[anchor_idx]
            for label in classes:
                if bool(label == anchor_label):
                    continue
                class_mask = labels == label
                if not class_mask.any():
                    continue
                weights = semantic[anchor_idx, class_mask]
                mass = weights.sum()
                if mass.detach().item() > 1.0e-12:
                    negative_proto = (weights.unsqueeze(1) * z[class_mask]).sum(dim=0) / mass
                    semantic_mass += float(mass.detach().cpu())
                else:
                    # A class with no above-threshold CA-hard pair is retained
                    # as an unweighted class prototype, preserving class balance.
                    negative_proto = z[class_mask].mean(dim=0)
                prototypes.append(F.normalize(negative_proto, dim=0))
            if len(prototypes) < 2:
                continue
            proto = torch.stack(prototypes, dim=0)
            logits = (z[anchor_idx] @ proto.t()) / self.tau
            losses.append(F.cross_entropy(logits.view(1, -1), torch.zeros(1, dtype=torch.long, device=z.device)))
            prototype_count += len(prototypes) - 1

        if not losses:
            return zero, metrics
        loss = torch.stack(losses).mean()
        metrics["contextual_negative_prototype_nce"] = float(loss.detach().cpu())
        metrics["contextual_negative_prototype_nce_anchors"] = float(len(losses))
        metrics["contextual_negative_prototype_nce_prototypes"] = float(prototype_count)
        metrics["contextual_negative_prototype_nce_semantic_mass"] = semantic_mass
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

    def _anchored_negative_uniformity_loss(
        self,
        z: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
        reliability_weights: torch.Tensor,
        zero: torch.Tensor,
        *,
        gated: bool,
        stable: bool = False,
        thresholded: bool = False,
        stratified: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if stratified:
            metric_name = "stratified_stable_gated_anchor_negative_uniformity"
        elif thresholded:
            metric_name = "thresholded_stable_gated_anchor_negative_uniformity"
        elif stable:
            metric_name = "stable_gated_anchor_negative_uniformity"
        else:
            metric_name = "gated_anchor_negative_uniformity" if gated else "anchor_negative_uniformity"
        metrics = {
            metric_name: 0.0,
            f"{metric_name}_anchors": 0.0,
            f"{metric_name}_gate_mean": 0.0,
        }
        weights = reliability_weights.to(dtype=z.dtype).clamp(min=0.0) * neg_mask.float()
        weights = weights.masked_fill(torch.eye(z.size(0), dtype=torch.bool, device=z.device), 0.0)
        row_weight = weights.sum(dim=1)
        usable = row_weight > 1.0e-12
        if not usable.any():
            return zero, metrics

        cosine = z @ z.t()
        if stratified:
            weights = self._stratify_anchor_negative_weights(cosine, weights)
            row_weight = weights.sum(dim=1)
            usable = row_weight > 1.0e-12
            if not usable.any():
                return zero, metrics

        logits = (cosine / self.tau) + torch.log(weights.clamp_min(1.0e-12))
        logits = logits.masked_fill(weights <= 1.0e-12, -1.0e9)
        row_loss = torch.logsumexp(logits, dim=1) - torch.log(row_weight.clamp_min(1.0e-12))

        gate = torch.ones_like(row_loss)
        if (gated or stable) and pos_mask.any():
            pos_weights = pos_mask.float()
            pos_count = pos_weights.sum(dim=1)
            has_pos = pos_count > 1.0e-12
            pos_center = (cosine * pos_weights).sum(dim=1) / pos_count.clamp_min(1.0e-12)
            neg_center = (cosine * weights).sum(dim=1) / row_weight.clamp_min(1.0e-12)
            separation_gate = torch.sigmoid((pos_center - neg_center) / self.anchor_gate_temperature)
            if stable:
                pos_var = ((cosine - pos_center.view(-1, 1)).pow(2) * pos_weights).sum(dim=1)
                pos_var = pos_var / pos_count.clamp_min(1.0e-12)
                stability_gate = torch.sigmoid((pos_center - pos_var - self.hard_margin) / self.anchor_gate_temperature)
                anchor_gate = separation_gate * stability_gate
            else:
                anchor_gate = separation_gate
            gate = torch.where(
                has_pos,
                anchor_gate,
                torch.zeros_like(row_loss),
            ).detach()
            usable = usable & has_pos
            if thresholded and self.ambiguous_negative_suppression > 0.0:
                usable = usable & (gate >= self.ambiguous_negative_suppression)
        if not usable.any():
            return zero, metrics

        if self.negative_anchor_budget > 0.0:
            row_loss = torch.minimum(row_loss, torch.full_like(row_loss, self.negative_anchor_budget))
        loss = (gate[usable] * row_loss[usable]).mean()
        metrics[metric_name] = float(loss.detach().cpu())
        metrics[f"{metric_name}_anchors"] = float(usable.detach().sum().cpu())
        metrics[f"{metric_name}_gate_mean"] = float(gate[usable].detach().mean().cpu())
        return loss, metrics

    def _stratify_anchor_negative_weights(self, cosine: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        balanced = torch.zeros_like(weights)
        for row_idx in range(weights.size(0)):
            active = weights[row_idx] > 1.0e-12
            count = int(active.detach().sum().cpu())
            if count == 0:
                continue
            active_idx = active.nonzero(as_tuple=False).flatten()
            order = torch.argsort(cosine[row_idx, active_idx], descending=False)
            sorted_idx = active_idx[order]
            splits = [
                sorted_idx[: max(1, count // 3)],
                sorted_idx[max(1, count // 3) : max(2, (2 * count) // 3)],
                sorted_idx[max(2, (2 * count) // 3) :],
            ]
            non_empty = [idx for idx in splits if idx.numel() > 0]
            if not non_empty:
                continue
            bin_mass = 1.0 / float(len(non_empty))
            for idx in non_empty:
                bin_weights = weights[row_idx, idx]
                total = bin_weights.sum().clamp_min(1.0e-12)
                balanced[row_idx, idx] = bin_mass * bin_weights / total
        return balanced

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

    def _curriculum_diverse_negative_margin_loss(
        self,
        z: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
        reliability_weights: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        metrics = {
            "curriculum_diverse_negative_margin": 0.0,
            "curriculum_diverse_negative_margin_anchors": 0.0,
            "curriculum_diverse_negative_margin_pairs": 0.0,
            "curriculum_diverse_negative_gate_mean": 0.0,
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

        k = min(max(1, int(self.negative_noise_samples)), max(1, z.size(0) - 1))
        score = cosine.detach() + torch.log(weights.clamp_min(1.0e-12))
        score = score.masked_fill(weights <= 1.0e-12, -1.0e9)
        top_values, top_idx = torch.topk(score, k=k, dim=1)
        selected = torch.zeros_like(weights)
        top_weights = weights.gather(1, top_idx) * (top_values > -1.0e8).to(dtype=z.dtype)
        selected.scatter_(1, top_idx, top_weights)

        selected_weight = selected.sum(dim=1)
        usable = usable & (selected_weight > 1.0e-12)
        if not usable.any():
            return zero, metrics

        boundary = (pos_center - self.hard_margin).view(-1, 1)
        violation = F.relu(cosine - boundary).pow(2)
        per_anchor = (selected * violation).sum(dim=1) / selected_weight.clamp_min(1.0e-12)
        if self.negative_anchor_budget > 0.0:
            per_anchor = torch.minimum(per_anchor, torch.full_like(per_anchor, self.negative_anchor_budget))
        loss = (gate[usable] * per_anchor[usable]).mean()
        metrics["curriculum_diverse_negative_margin"] = float(loss.detach().cpu())
        metrics["curriculum_diverse_negative_margin_anchors"] = float(usable.detach().sum().cpu())
        metrics["curriculum_diverse_negative_margin_pairs"] = float((selected > 1.0e-12).detach().sum().cpu())
        metrics["curriculum_diverse_negative_gate_mean"] = float(gate[usable].detach().mean().cpu())
        return loss, metrics

    def _stable_anchor_negative_margin_loss(
        self,
        z: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
        reliability_weights: torch.Tensor,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        metrics = {
            "stable_anchor_negative_margin": 0.0,
            "stable_anchor_negative_margin_anchors": 0.0,
            "stable_anchor_negative_margin_pairs": 0.0,
            "stable_anchor_negative_gate_mean": 0.0,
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
        pos_var = ((cosine - pos_center.view(-1, 1)).pow(2) * pos_weights).sum(dim=1)
        pos_var = pos_var / pos_count.clamp_min(1.0e-12)
        neg_center = (cosine * weights).sum(dim=1) / row_weight.clamp_min(1.0e-12)
        separation_gate = torch.sigmoid((pos_center - neg_center) / self.anchor_gate_temperature)
        stability_gate = torch.sigmoid((pos_center - pos_var - self.hard_margin) / self.anchor_gate_temperature)
        gate = (separation_gate * stability_gate).detach()

        boundary = (pos_center - pos_var.clamp_min(1.0e-12).sqrt() - self.hard_margin).view(-1, 1)
        violation = F.relu(cosine - boundary).pow(2)
        per_anchor = (weights * violation).sum(dim=1) / row_weight.clamp_min(1.0e-12)
        if self.negative_anchor_budget > 0.0:
            per_anchor = torch.minimum(per_anchor, torch.full_like(per_anchor, self.negative_anchor_budget))
        loss = (gate[usable] * per_anchor[usable]).mean()
        metrics["stable_anchor_negative_margin"] = float(loss.detach().cpu())
        metrics["stable_anchor_negative_margin_anchors"] = float(usable.detach().sum().cpu())
        metrics["stable_anchor_negative_margin_pairs"] = float((weights > 1.0e-12).detach().sum().cpu())
        metrics["stable_anchor_negative_gate_mean"] = float(gate[usable].detach().mean().cpu())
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
            "stable_filtered_hard_noise": 0.0,
            "stable_filtered_hard_noise_pairs": 0.0,
            "stable_filtered_hard_noise_gate_mean": 0.0,
            "stable_filtered_hard_noise_active_anchors": 0.0,
            "contextual_semihard_noise": 0.0,
            "contextual_semihard_noise_pairs": 0.0,
            "contextual_semihard_noise_anchors": 0.0,
            "contextual_semihard_noise_selected_pairs": 0.0,
            "contextual_semihard_noise_semantic_weight_mean": 0.0,
            "contextual_semihard_noise_cosine_mean": 0.0,
            "contextual_bandpass_noise": 0.0,
            "contextual_bandpass_noise_pairs": 0.0,
            "contextual_bandpass_noise_anchors": 0.0,
            "contextual_bandpass_noise_selected_pairs": 0.0,
            "contextual_bandpass_noise_semantic_weight_mean": 0.0,
            "contextual_bandpass_noise_cosine_mean": 0.0,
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
            "prototype_guarded_adaptive_dim_projected_noise": 0.0,
            "prototype_guarded_adaptive_dim_projected_noise_pairs": 0.0,
            "prototype_guarded_adaptive_dim_projected_noise_accept_rate": 0.0,
            "prototype_guarded_adaptive_dim_projected_dims": 0.0,
            "balanced_hard_mixup": 0.0,
            "balanced_hard_mixup_pairs": 0.0,
            "balanced_hard_mixup_classes": 0.0,
            "prototype_margin": 0.0,
            "prototype_margin_pairs": 0.0,
            "compact_prototype_margin": 0.0,
            "compact_prototype_compactness": 0.0,
            "compact_prototype_pairs": 0.0,
            "positive_prototype_compactness": 0.0,
            "positive_prototype_compactness_classes": 0.0,
            "prototype_nce": 0.0,
            "prototype_nce_classes": 0.0,
            "balanced_prototype_nce": 0.0,
            "balanced_prototype_nce_classes": 0.0,
            "contextual_negative_prototype_nce": 0.0,
            "contextual_negative_prototype_nce_anchors": 0.0,
            "contextual_negative_prototype_nce_prototypes": 0.0,
            "contextual_negative_prototype_nce_semantic_mass": 0.0,
            "negative_uniformity": 0.0,
            "negative_uniformity_pairs": 0.0,
            "anchor_negative_uniformity": 0.0,
            "anchor_negative_uniformity_anchors": 0.0,
            "anchor_negative_uniformity_gate_mean": 0.0,
            "gated_anchor_negative_uniformity": 0.0,
            "gated_anchor_negative_uniformity_anchors": 0.0,
            "gated_anchor_negative_uniformity_gate_mean": 0.0,
            "stable_gated_anchor_negative_uniformity": 0.0,
            "stable_gated_anchor_negative_uniformity_anchors": 0.0,
            "stable_gated_anchor_negative_uniformity_gate_mean": 0.0,
            "thresholded_stable_gated_anchor_negative_uniformity": 0.0,
            "thresholded_stable_gated_anchor_negative_uniformity_anchors": 0.0,
            "thresholded_stable_gated_anchor_negative_uniformity_gate_mean": 0.0,
            "stratified_stable_gated_anchor_negative_uniformity": 0.0,
            "stratified_stable_gated_anchor_negative_uniformity_anchors": 0.0,
            "stratified_stable_gated_anchor_negative_uniformity_gate_mean": 0.0,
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
            "curriculum_diverse_negative_margin": 0.0,
            "curriculum_diverse_negative_margin_anchors": 0.0,
            "curriculum_diverse_negative_margin_pairs": 0.0,
            "curriculum_diverse_negative_gate_mean": 0.0,
            "stable_anchor_negative_margin": 0.0,
            "stable_anchor_negative_margin_anchors": 0.0,
            "stable_anchor_negative_margin_pairs": 0.0,
            "stable_anchor_negative_gate_mean": 0.0,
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

        if "stable_filtered_hard_noise" in self.negative_schemes and self.hard_negative_noise_weight > 0.0:
            stable_weights, stable_metrics = self._stable_hard_noise_weights(
                z,
                pos_mask,
                hard_pair_weights,
                reliability_weights,
            )
            loss, count = self._noise_margin_loss(z, stable_weights, zero)
            total = total + self.hard_negative_noise_weight * loss
            metrics["stable_filtered_hard_noise"] = float(loss.detach().cpu())
            metrics["stable_filtered_hard_noise_pairs"] = count
            metrics.update(stable_metrics)

        for scheme, bandpass in (
            ("contextual_semihard_noise", False),
            ("contextual_bandpass_noise", True),
        ):
            if scheme not in self.negative_schemes or self.hard_negative_noise_weight <= 0.0:
                continue
            semantic_weights, semantic_metrics = self._contextual_semihard_weights(
                z,
                pos_mask,
                neg_mask,
                hard_pair_weights,
                reliability_weights,
                bandpass=bandpass,
            )
            loss, count = self._noise_margin_loss(z, semantic_weights, zero)
            total = total + self.hard_negative_noise_weight * loss
            metrics[scheme] = float(loss.detach().cpu())
            metrics[f"{scheme}_pairs"] = count
            metrics.update(semantic_metrics)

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

        if "positive_prototype_compactness" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, positive_compact_metrics = self._positive_prototype_compactness_loss(z, y, zero)
            total = total + self.projected_negative_weight * loss
            metrics.update(positive_compact_metrics)

        if "prototype_nce" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, proto_nce_metrics = self._prototype_nce_loss(z, y, zero)
            total = total + self.projected_negative_weight * loss
            metrics.update(proto_nce_metrics)

        if "balanced_prototype_nce" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, balanced_proto_nce_metrics = self._prototype_nce_loss(z, y, zero, balanced=True)
            total = total + self.projected_negative_weight * loss
            metrics.update(balanced_proto_nce_metrics)

        if "contextual_negative_prototype_nce" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, contextual_proto_metrics = self._contextual_negative_prototype_nce_loss(
                z,
                y,
                pos_mask,
                neg_mask,
                hard_pair_weights,
                zero,
            )
            total = total + self.projected_negative_weight * loss
            metrics.update(contextual_proto_metrics)

        if "negative_uniformity" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, uniform_metrics = self._negative_uniformity_loss(z, neg_mask, zero)
            total = total + self.projected_negative_weight * loss
            metrics.update(uniform_metrics)

        if "anchor_negative_uniformity" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, anchor_uniform_metrics = self._anchored_negative_uniformity_loss(
                z,
                pos_mask,
                neg_mask,
                reliability_weights,
                zero,
                gated=False,
                stable=False,
                thresholded=False,
            )
            total = total + self.projected_negative_weight * loss
            metrics.update(anchor_uniform_metrics)

        if "gated_anchor_negative_uniformity" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, gated_anchor_uniform_metrics = self._anchored_negative_uniformity_loss(
                z,
                pos_mask,
                neg_mask,
                reliability_weights,
                zero,
                gated=True,
                stable=False,
                thresholded=False,
            )
            total = total + self.projected_negative_weight * loss
            metrics.update(gated_anchor_uniform_metrics)

        if "stable_gated_anchor_negative_uniformity" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, stable_anchor_uniform_metrics = self._anchored_negative_uniformity_loss(
                z,
                pos_mask,
                neg_mask,
                reliability_weights,
                zero,
                gated=True,
                stable=True,
                thresholded=False,
            )
            total = total + self.projected_negative_weight * loss
            metrics.update(stable_anchor_uniform_metrics)

        if (
            "thresholded_stable_gated_anchor_negative_uniformity" in self.negative_schemes
            and self.projected_negative_weight > 0.0
        ):
            loss, thresholded_anchor_uniform_metrics = self._anchored_negative_uniformity_loss(
                z,
                pos_mask,
                neg_mask,
                reliability_weights,
                zero,
                gated=True,
                stable=True,
                thresholded=True,
            )
            total = total + self.projected_negative_weight * loss
            metrics.update(thresholded_anchor_uniform_metrics)

        if (
            "stratified_stable_gated_anchor_negative_uniformity" in self.negative_schemes
            and self.projected_negative_weight > 0.0
        ):
            loss, stratified_anchor_uniform_metrics = self._anchored_negative_uniformity_loss(
                z,
                pos_mask,
                neg_mask,
                reliability_weights,
                zero,
                gated=True,
                stable=True,
                thresholded=False,
                stratified=True,
            )
            total = total + self.projected_negative_weight * loss
            metrics.update(stratified_anchor_uniform_metrics)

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

        if "curriculum_diverse_negative_margin" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, curriculum_metrics = self._curriculum_diverse_negative_margin_loss(
                z,
                pos_mask,
                neg_mask,
                reliability_weights,
                zero,
            )
            total = total + self.projected_negative_weight * loss
            metrics.update(curriculum_metrics)

        if "stable_anchor_negative_margin" in self.negative_schemes and self.projected_negative_weight > 0.0:
            loss, stable_metrics = self._stable_anchor_negative_margin_loss(
                z,
                pos_mask,
                neg_mask,
                reliability_weights,
                zero,
            )
            total = total + self.projected_negative_weight * loss
            metrics.update(stable_metrics)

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

        if (
            "prototype_guarded_adaptive_dim_projected_noise" in self.negative_schemes
            and self.dimdrop_negative_weight > 0.0
        ):
            dim_scale, important_mask = self._adaptive_dimension_scale(z, y, valid, pos_mask, zero)
            proto_reliability = self._prototype_reliability_weights(z, y, neg_mask)
            guarded_weights = reliability_weights.detach().clamp(min=0.0) * proto_reliability
            if hard_pair_weights.detach().sum().item() > 1.0e-12:
                guarded_weights = torch.maximum(guarded_weights, hard_pair_weights * proto_reliability)
            loss, guarded_metrics = self._projected_filtered_noise_loss(
                z,
                y,
                neg_mask,
                guarded_weights,
                zero,
                metric_prefix="prototype_guarded_adaptive_dim_projected_noise",
                dim_scale=dim_scale,
            )
            total = total + self.dimdrop_negative_weight * loss
            metrics.update(guarded_metrics)
            metrics["prototype_guarded_adaptive_dim_projected_dims"] = float(important_mask.detach().sum().cpu())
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
        class_logits: torch.Tensor | None,
        semantic_features: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        assert self.affinity_mlp is not None
        pair_features = self.pair_features[ids][:, ids]
        pair_logits = self.affinity_mlp(pair_features).squeeze(-1)
        pair_affinity = torch.sigmoid(pair_logits).masked_fill(~valid, 0.0)

        infonce_metrics: dict[str, float] = {}
        infonce_reliable_importance = "contextual_infonce_reliable_importance" in self.negative_schemes
        infonce_bandpass_importance = "contextual_infonce_bandpass_importance" in self.negative_schemes
        infonce_importance = "contextual_infonce_importance" in self.negative_schemes
        infonce_bandpass = "contextual_infonce_bandpass" in self.negative_schemes
        infonce_topk = "contextual_infonce_topk" in self.negative_schemes
        infonce_positive_band = "contextual_infonce_positive_band" in self.negative_schemes
        infonce_adaptive_band = "contextual_infonce_adaptive_band" in self.negative_schemes
        infonce_lcb_band = "contextual_infonce_lcb_band" in self.negative_schemes
        infonce_lcb_consistent = "contextual_infonce_lcb_consistent" in self.negative_schemes
        infonce_quantile_consistent = "contextual_infonce_quantile_consistent" in self.negative_schemes
        infonce_curriculum_band = "contextual_infonce_curriculum_band" in self.negative_schemes
        infonce_adaptive_sparse = "contextual_infonce_adaptive_sparse" in self.negative_schemes
        infonce_lcb_sparse = "contextual_infonce_lcb_sparse" in self.negative_schemes
        infonce_lcb_sparse_consistent = "contextual_infonce_lcb_sparse_consistent" in self.negative_schemes
        infonce_lcb_kernel_consistent = "contextual_infonce_lcb_kernel_consistent" in self.negative_schemes
        infonce_positive_strata = "contextual_infonce_positive_strata" in self.negative_schemes
        infonce_false_negative = "contextual_infonce_false_negative_suppression" in self.negative_schemes
        infonce_density_ratio = "contextual_infonce_density_ratio" in self.negative_schemes
        infonce_debiased_ratio = "contextual_infonce_debiased_ratio" in self.negative_schemes
        infonce_consistent_debiased = "contextual_infonce_consistent_debiased" in self.negative_schemes
        progcl_relative = "contextual_progcl_relative_weight" in self.negative_schemes
        progcl_absolute = "contextual_progcl_absolute_weight" in self.negative_schemes
        infonce_stratified = self._contextual_stratified_kind()
        contrastive_logits = base_logits
        semantic_margin_importance: torch.Tensor | None = None
        if infonce_lcb_sparse_consistent:
            importance, infonce_metrics = self._contextual_lcb_sparse_importance(
                pair_affinity,
                pos_mask,
                neg_mask,
            )
            contrastive_logits = contrastive_logits + torch.log(importance)
            semantic_margin_importance = importance.detach()
        elif infonce_lcb_kernel_consistent:
            importance, infonce_metrics = self._contextual_lcb_kernel_importance(
                pair_affinity,
                pos_mask,
                neg_mask,
            )
            contrastive_logits = contrastive_logits + torch.log(importance)
            semantic_margin_importance = importance.detach()
        elif infonce_consistent_debiased:
            importance, infonce_metrics = self._contextual_consistent_debiased_importance(
                pair_affinity,
                pos_mask,
                neg_mask,
            )
            contrastive_logits = contrastive_logits + torch.log(importance)
            semantic_margin_importance = importance.detach()
        elif infonce_debiased_ratio:
            importance, infonce_metrics = self._contextual_debiased_ratio_importance(
                pair_affinity,
                pos_mask,
                neg_mask,
            )
            contrastive_logits = contrastive_logits + torch.log(importance)
        elif infonce_density_ratio:
            importance, infonce_metrics = self._contextual_density_ratio_importance(
                pair_affinity,
                pos_mask,
                neg_mask,
            )
            contrastive_logits = contrastive_logits + torch.log(importance)
        elif infonce_lcb_sparse:
            importance, infonce_metrics = self._contextual_lcb_sparse_importance(
                pair_affinity,
                pos_mask,
                neg_mask,
            )
            contrastive_logits = contrastive_logits + torch.log(importance)
        elif infonce_adaptive_sparse:
            importance, infonce_metrics = self._contextual_adaptive_sparse_importance(
                pair_affinity,
                pos_mask,
                neg_mask,
            )
            contrastive_logits = contrastive_logits + torch.log(importance)
        elif progcl_relative or progcl_absolute:
            importance, infonce_metrics = self._contextual_progcl_importance(
                z,
                pair_affinity,
                pos_mask,
                neg_mask,
                relative=progcl_relative,
            )
            contrastive_logits = contrastive_logits + torch.log(importance)
        elif infonce_false_negative:
            importance, infonce_metrics = self._contextual_false_negative_importance(
                pair_affinity,
                pos_mask,
                neg_mask,
            )
            contrastive_logits = contrastive_logits + torch.log(importance)
        elif infonce_positive_strata:
            importance, infonce_metrics = self._contextual_positive_strata_importance(
                pair_affinity,
                pos_mask,
                neg_mask,
            )
            contrastive_logits = contrastive_logits + torch.log(importance)
        elif infonce_stratified is not None:
            importance, infonce_metrics = self._contextual_infonce_stratified_importance(
                pair_affinity,
                neg_mask,
                kind=infonce_stratified,
            )
            contrastive_logits = contrastive_logits + torch.log(importance)
        elif infonce_reliable_importance or infonce_bandpass_importance or infonce_importance:
            importance, infonce_metrics = self._contextual_infonce_importance(
                pair_affinity,
                neg_mask,
                bandpass=infonce_bandpass_importance,
                reliable=infonce_reliable_importance,
            )
            contrastive_logits = contrastive_logits + torch.log(importance)
        elif infonce_curriculum_band or infonce_quantile_consistent or infonce_lcb_consistent or infonce_lcb_band or infonce_adaptive_band or infonce_positive_band or infonce_bandpass or infonce_topk:
            if infonce_curriculum_band:
                sampled_negatives, infonce_metrics = self._contextual_curriculum_band_mask(
                    pair_affinity,
                    pos_mask,
                    neg_mask,
                )
            elif infonce_quantile_consistent:
                sampled_negatives, infonce_metrics = self._contextual_quantile_band_mask(
                    pair_affinity,
                    pos_mask,
                    neg_mask,
                )
                semantic_margin_importance = sampled_negatives.float().detach()
            elif infonce_lcb_consistent or infonce_lcb_band:
                sampled_negatives, infonce_metrics = self._contextual_lcb_band_mask(
                    pair_affinity,
                    pos_mask,
                    neg_mask,
                )
                if infonce_lcb_consistent:
                    semantic_margin_importance = sampled_negatives.float().detach()
            elif infonce_adaptive_band:
                sampled_negatives, infonce_metrics = self._contextual_adaptive_band_mask(
                    pair_affinity,
                    pos_mask,
                    neg_mask,
                )
            elif infonce_positive_band:
                sampled_negatives, infonce_metrics = self._contextual_positive_band_mask(
                    pair_affinity,
                    pos_mask,
                    neg_mask,
                )
            else:
                sampled_negatives, infonce_metrics = self._contextual_infonce_negative_mask(
                    pair_affinity,
                    neg_mask,
                    bandpass=infonce_bandpass,
                )
            contrastive_valid = pos_mask | sampled_negatives
            contrastive_logits = contrastive_logits.masked_fill(~contrastive_valid, -1.0e9)

        log_denom = torch.logsumexp(contrastive_logits, dim=1)
        memory_kind = self._contextual_memory_kind()
        if memory_kind is not None:
            with torch.no_grad():
                memory_features = self.pair_features[ids]
                memory_affinity = torch.sigmoid(self.affinity_mlp(memory_features).squeeze(-1))
            memory_lse, memory_metrics = self._contextual_memory_logsumexp(
                z,
                y,
                ids,
                memory_affinity,
                neg_mask.sum(dim=1),
            )
            log_denom = torch.logaddexp(log_denom, memory_lse)
            infonce_metrics.update(memory_metrics)
        log_prob = contrastive_logits - log_denom.view(-1, 1)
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
        if semantic_margin_importance is not None:
            hard_pair_weight = hard_pair_weight * semantic_margin_importance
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

        triplet = zero
        triplet_metrics: dict[str, float] = {}
        if "contextual_semantic_triplet" in self.negative_schemes and self.semantic_negative_mix > 0.0:
            triplet, triplet_metrics = self._contextual_semantic_triplet_loss(
                z,
                pair_affinity.detach(),
                pos_mask,
                neg_mask,
                zero,
            )
        encoder_triplet = zero
        encoder_triplet_metrics: dict[str, float] = {}
        if (
            "contextual_semantic_encoder_triplet" in self.negative_schemes
            and self.semantic_negative_mix > 0.0
            and semantic_features is not None
        ):
            encoder_triplet, raw_encoder_metrics = self._contextual_semantic_triplet_loss(
                F.normalize(semantic_features, dim=-1),
                pair_affinity.detach(),
                pos_mask,
                neg_mask,
                zero,
            )
            encoder_triplet_metrics = {
                name.replace("contextual_semantic_triplet", "contextual_semantic_encoder_triplet"): value
                for name, value in raw_encoder_metrics.items()
            }
        semantic_mixup = zero
        semantic_mixup_metrics: dict[str, float] = {}
        semantic_mixup_weight = self.semantic_negative_mix
        curriculum_semantic_mixup = "contextual_semantic_curriculum_mixup_nce" in self.negative_schemes
        stopgrad_semantic_mixup = "contextual_semantic_stopgrad_mixup_nce" in self.negative_schemes
        if curriculum_semantic_mixup:
            semantic_mixup_weight *= min(1.0, max(0.0, float(self.semantic_training_progress)))
        if (
            {
                "contextual_semantic_mixup_nce",
                "contextual_semantic_curriculum_mixup_nce",
                "contextual_semantic_stopgrad_mixup_nce",
            }
            & self.negative_schemes
            and semantic_mixup_weight > 0.0
        ):
            semantic_mixup, semantic_mixup_metrics = self._contextual_semantic_mixup_nce_loss(
                z,
                pair_affinity.detach(),
                pos_mask,
                neg_mask,
                zero,
                stop_gradient=stopgrad_semantic_mixup,
            )
            if curriculum_semantic_mixup:
                semantic_mixup_metrics["contextual_semantic_curriculum_mixup_nce_scale"] = float(
                    semantic_mixup_weight
                )
        semantic_bridge_mixup = zero
        semantic_bridge_mixup_metrics: dict[str, float] = {}
        stopgrad_bridge_mixup = (
            "contextual_semantic_bridge_stopgrad_mixup_nce" in self.negative_schemes
        )
        if (
            {
                "contextual_semantic_bridge_mixup_nce",
                "contextual_semantic_bridge_stopgrad_mixup_nce",
            }
            & self.negative_schemes
            and self.semantic_negative_mix > 0.0
        ):
            semantic_bridge_mixup, semantic_bridge_mixup_metrics = (
                self._contextual_semantic_bridge_mixup_nce_loss(
                    z,
                    pair_affinity.detach(),
                    pos_mask,
                    neg_mask,
                    zero,
                    stop_gradient=stopgrad_bridge_mixup,
                )
            )
        semantic_adaptive_margin = zero
        semantic_adaptive_margin_metrics: dict[str, float] = {}
        if "contextual_semantic_adaptive_margin" in self.negative_schemes and self.semantic_negative_mix > 0.0:
            semantic_adaptive_margin, semantic_adaptive_margin_metrics = (
                self._contextual_semantic_adaptive_margin_loss(
                    z,
                    pair_affinity.detach(),
                    neg_mask,
                    zero,
                )
            )
        semantic_logit_ranking = zero
        semantic_logit_ranking_metrics: dict[str, float] = {}
        semantic_logit_ranking_weight = self.semantic_negative_mix
        curriculum_logit_ranking = (
            "contextual_semantic_curriculum_logit_ranking" in self.negative_schemes
        )
        if curriculum_logit_ranking:
            semantic_logit_ranking_weight *= min(
                1.0,
                max(0.0, float(self.semantic_training_progress)),
            )
        if (
            {
                "contextual_semantic_logit_ranking",
                "contextual_semantic_curriculum_logit_ranking",
            }
            & self.negative_schemes
            and semantic_logit_ranking_weight > 0.0
            and class_logits is not None
        ):
            semantic_logit_ranking, semantic_logit_ranking_metrics = (
                self._contextual_semantic_logit_ranking_loss(
                    class_logits,
                    y,
                    pair_affinity.detach(),
                    pos_mask,
                    neg_mask,
                    zero,
                )
            )
            if curriculum_logit_ranking:
                semantic_logit_ranking_metrics[
                    "contextual_semantic_curriculum_logit_ranking_scale"
                ] = float(semantic_logit_ranking_weight)
        semantic_class_margin = zero
        semantic_class_margin_metrics: dict[str, float] = {}
        if (
            "contextual_semantic_class_margin" in self.negative_schemes
            and self.semantic_negative_mix > 0.0
            and class_logits is not None
        ):
            semantic_class_margin, semantic_class_margin_metrics = (
                self._contextual_semantic_class_margin_loss(
                    class_logits,
                    y,
                    pair_affinity.detach(),
                    pos_mask,
                    neg_mask,
                    zero,
                )
            )
        total = (
            contrastive
            + self.hard_margin_weight * hard_margin
            + self.affinity_supervision_weight * affinity_supervision
            + augmented
            + self.semantic_negative_mix * triplet
            + self.semantic_negative_mix * encoder_triplet
            + semantic_mixup_weight * semantic_mixup
            + self.semantic_negative_mix * semantic_bridge_mixup
            + self.semantic_negative_mix * semantic_adaptive_margin
            + semantic_logit_ranking_weight * semantic_logit_ranking
            + self.semantic_negative_mix * semantic_class_margin
        )
        metrics = {
            "contrastive": float(contrastive.detach().cpu()),
            "hard_margin": float(hard_margin.detach().cpu()),
            "hard_pairs": hard_pair_count,
            "affinity_supervision": float(affinity_supervision.detach().cpu()),
            "affinity_mean": float(pair_affinity[valid].mean().detach().cpu()) if valid.any() else 0.0,
        }
        metrics.update(infonce_metrics)
        metrics.update(aug_metrics)
        metrics.update(triplet_metrics)
        metrics.update(encoder_triplet_metrics)
        metrics.update(semantic_mixup_metrics)
        metrics.update(semantic_bridge_mixup_metrics)
        metrics.update(semantic_adaptive_margin_metrics)
        metrics.update(semantic_logit_ranking_metrics)
        metrics.update(semantic_class_margin_metrics)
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

    def forward(
        self,
        z: torch.Tensor, # 经projector normalize后的图表示，【batch_size, feature dim】
        y: torch.Tensor, # 图的类别标签，【batch_size, 1】，用于构建正负样本对
        matrix_id: torch.Tensor,
        class_logits: torch.Tensor | None = None, # 分类器输出的原始分数。【batch_size, num_classes】
        semantic_features: torch.Tensor | None = None, # 生成 z 之前的图表示 h，不一定会用到
    ) -> tuple[torch.Tensor, dict[str, float]]:
        batch_size = z.size(0)
        zero = z.sum() * 0.0
        if batch_size < 2:
            self._update_contextual_memory(z, y.view(-1).long(), matrix_id.view(-1).long())
            metrics = {
                "contrastive": 0.0,
                "hard_margin": 0.0,
                "hard_pairs": 0.0,
                "affinity_supervision": 0.0,
                "affinity_mean": 0.0,
            }
            metrics.update(self.order_scalar_metrics())
            return zero, metrics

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
            result = self._forward_learned(
                z,
                y,
                ids,
                valid,
                same,
                pos_mask,
                neg_mask,
                base_logits,
                zero,
                class_logits,
                semantic_features,
            )
            self._update_contextual_memory(z, y, ids)
            return result

        anchor_scalers = self.effective_class_scalers()[y]
        anchor_thresholds = self.hard_thresholds[y]
        contrastive_num = zero
        contrastive_den = zero
        hard_num = zero
        hard_den = zero
        hard_pair_count = 0.0
        hard_noise_weights = torch.zeros_like(cosine)
        reliable_negative_weights = torch.zeros_like(cosine)
        infonce_metric_sums: dict[str, float] = {}
        infonce_metric_orders = 0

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
            infonce_reliable_importance = "contextual_infonce_reliable_importance" in self.negative_schemes
            infonce_bandpass_importance = "contextual_infonce_bandpass_importance" in self.negative_schemes
            infonce_importance = "contextual_infonce_importance" in self.negative_schemes
            infonce_bandpass = "contextual_infonce_bandpass" in self.negative_schemes
            infonce_topk = "contextual_infonce_topk" in self.negative_schemes
            infonce_positive_band = "contextual_infonce_positive_band" in self.negative_schemes
            infonce_adaptive_band = "contextual_infonce_adaptive_band" in self.negative_schemes
            infonce_lcb_band = "contextual_infonce_lcb_band" in self.negative_schemes
            infonce_lcb_consistent = "contextual_infonce_lcb_consistent" in self.negative_schemes
            infonce_quantile_consistent = "contextual_infonce_quantile_consistent" in self.negative_schemes
            infonce_curriculum_band = "contextual_infonce_curriculum_band" in self.negative_schemes
            infonce_adaptive_sparse = "contextual_infonce_adaptive_sparse" in self.negative_schemes
            infonce_lcb_sparse = "contextual_infonce_lcb_sparse" in self.negative_schemes
            infonce_lcb_sparse_consistent = "contextual_infonce_lcb_sparse_consistent" in self.negative_schemes
            infonce_lcb_kernel_consistent = "contextual_infonce_lcb_kernel_consistent" in self.negative_schemes
            infonce_positive_strata = "contextual_infonce_positive_strata" in self.negative_schemes
            infonce_false_negative = "contextual_infonce_false_negative_suppression" in self.negative_schemes
            infonce_density_ratio = "contextual_infonce_density_ratio" in self.negative_schemes
            infonce_debiased_ratio = "contextual_infonce_debiased_ratio" in self.negative_schemes
            infonce_consistent_debiased = "contextual_infonce_consistent_debiased" in self.negative_schemes
            progcl_relative = "contextual_progcl_relative_weight" in self.negative_schemes
            progcl_absolute = "contextual_progcl_absolute_weight" in self.negative_schemes
            infonce_stratified = self._contextual_stratified_kind()
            order_infonce_metrics: dict[str, float] = {}
            semantic_margin_importance: torch.Tensor | None = None
            if infonce_lcb_sparse_consistent:
                importance, order_infonce_metrics = self._contextual_lcb_sparse_importance(
                    wl_pair,
                    order_pos_mask,
                    order_neg_mask,
                )
                logits = base_logits + self.hard_logit_boost * hard_strength * importance
                logits = logits + torch.log(importance)
                semantic_margin_importance = importance.detach()
            elif infonce_lcb_kernel_consistent:
                importance, order_infonce_metrics = self._contextual_lcb_kernel_importance(
                    wl_pair,
                    order_pos_mask,
                    order_neg_mask,
                )
                logits = base_logits + self.hard_logit_boost * hard_strength * importance
                logits = logits + torch.log(importance)
                semantic_margin_importance = importance.detach()
            elif infonce_consistent_debiased:
                importance, order_infonce_metrics = self._contextual_consistent_debiased_importance(
                    wl_pair,
                    order_pos_mask,
                    order_neg_mask,
                )
                logits = base_logits + self.hard_logit_boost * hard_strength * importance
                logits = logits + torch.log(importance)
                semantic_margin_importance = importance.detach()
            elif infonce_debiased_ratio:
                importance, order_infonce_metrics = self._contextual_debiased_ratio_importance(
                    wl_pair,
                    order_pos_mask,
                    order_neg_mask,
                )
                logits = logits + torch.log(importance)
            elif infonce_density_ratio:
                importance, order_infonce_metrics = self._contextual_density_ratio_importance(
                    wl_pair,
                    order_pos_mask,
                    order_neg_mask,
                )
                logits = logits + torch.log(importance)
            elif infonce_lcb_sparse:
                importance, order_infonce_metrics = self._contextual_lcb_sparse_importance(
                    wl_pair,
                    order_pos_mask,
                    order_neg_mask,
                )
                logits = logits + torch.log(importance)
            elif infonce_adaptive_sparse:
                importance, order_infonce_metrics = self._contextual_adaptive_sparse_importance(
                    wl_pair,
                    order_pos_mask,
                    order_neg_mask,
                )
                logits = logits + torch.log(importance)
            elif progcl_relative or progcl_absolute:
                importance, order_infonce_metrics = self._contextual_progcl_importance(
                    z,
                    wl_pair,
                    order_pos_mask,
                    order_neg_mask,
                    relative=progcl_relative,
                )
                logits = logits + torch.log(importance)
            elif infonce_false_negative:
                importance, order_infonce_metrics = self._contextual_false_negative_importance(
                    wl_pair,
                    order_pos_mask,
                    order_neg_mask,
                )
                logits = logits + torch.log(importance)
            elif infonce_positive_strata:
                importance, order_infonce_metrics = self._contextual_positive_strata_importance(
                    wl_pair,
                    order_pos_mask,
                    order_neg_mask,
                )
                logits = logits + torch.log(importance)
            elif infonce_stratified is not None:
                importance, order_infonce_metrics = self._contextual_infonce_stratified_importance(
                    wl_pair,
                    order_neg_mask,
                    kind=infonce_stratified,
                )
                logits = logits + torch.log(importance)
            elif infonce_reliable_importance or infonce_bandpass_importance or infonce_importance:
                importance, order_infonce_metrics = self._contextual_infonce_importance(
                    wl_pair,
                    order_neg_mask,
                    bandpass=infonce_bandpass_importance,
                    reliable=infonce_reliable_importance,
                )
                logits = logits + torch.log(importance)
            elif infonce_curriculum_band or infonce_quantile_consistent or infonce_lcb_consistent or infonce_lcb_band or infonce_adaptive_band or infonce_positive_band or infonce_bandpass or infonce_topk:
                if infonce_curriculum_band:
                    sampled_negatives, order_infonce_metrics = self._contextual_curriculum_band_mask(
                        wl_pair,
                        order_pos_mask,
                        order_neg_mask,
                    )
                elif infonce_quantile_consistent:
                    sampled_negatives, order_infonce_metrics = self._contextual_quantile_band_mask(
                        wl_pair,
                        order_pos_mask,
                        order_neg_mask,
                    )
                    logits = base_logits + self.hard_logit_boost * hard_strength * sampled_negatives.float()
                    semantic_margin_importance = sampled_negatives.float().detach()
                elif infonce_lcb_consistent or infonce_lcb_band:
                    sampled_negatives, order_infonce_metrics = self._contextual_lcb_band_mask(
                        wl_pair,
                        order_pos_mask,
                        order_neg_mask,
                    )
                    if infonce_lcb_consistent:
                        logits = base_logits + self.hard_logit_boost * hard_strength * sampled_negatives.float()
                        semantic_margin_importance = sampled_negatives.float().detach()
                elif infonce_adaptive_band:
                    sampled_negatives, order_infonce_metrics = self._contextual_adaptive_band_mask(
                        wl_pair,
                        order_pos_mask,
                        order_neg_mask,
                    )
                elif infonce_positive_band:
                    sampled_negatives, order_infonce_metrics = self._contextual_positive_band_mask(
                        wl_pair,
                        order_pos_mask,
                        order_neg_mask,
                    )
                else:
                    sampled_negatives, order_infonce_metrics = self._contextual_infonce_negative_mask(
                        wl_pair,
                        order_neg_mask,
                        bandpass=infonce_bandpass,
                    )
                logits = logits.masked_fill(~(order_pos_mask | sampled_negatives), -1.0e9)
            log_denom = torch.logsumexp(logits, dim=1)
            memory_kind = self._contextual_memory_kind()
            if memory_kind is not None:
                memory_affinity = self.kernels[order_idx, ids].clamp(0.0, 1.0)
                memory_pair_valid = None
                if self.kernel_pair_masks is not None:
                    memory_pair_valid = self.kernel_pair_masks[order_idx, ids]
                memory_lse, memory_metrics = self._contextual_memory_logsumexp(
                    z,
                    y,
                    ids,
                    memory_affinity,
                    order_neg_mask.sum(dim=1),
                    pair_valid=memory_pair_valid,
                )
                log_denom = torch.logaddexp(log_denom, memory_lse)
                for name, value in memory_metrics.items():
                    order_infonce_metrics[name] = order_infonce_metrics.get(name, 0.0) + float(value)
            if order_infonce_metrics:
                for name, value in order_infonce_metrics.items():
                    infonce_metric_sums[name] = infonce_metric_sums.get(name, 0.0) + float(value)
                infonce_metric_orders += 1
            log_prob = logits - log_denom.view(-1, 1)
            pos_scores = torch.exp(wl_pair / self.wl_tau) * order_pos_mask.float()
            pos_norm = pos_scores.sum(dim=1, keepdim=True)
            usable = (pos_norm.squeeze(1) > 1.0e-12) & (scaler > 1.0e-12)
            if usable.any():
                q = pos_scores / (pos_norm + 1.0e-12)
                per_anchor = -(q * log_prob).sum(dim=1)
                contrastive_num = contrastive_num + (scaler[usable] * per_anchor[usable]).sum()
                contrastive_den = contrastive_den + scaler[usable].sum()

            hard_pair_weight = hard_strength * scaler.view(-1, 1)
            if semantic_margin_importance is not None:
                hard_pair_weight = hard_pair_weight * semantic_margin_importance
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

        triplet = zero
        triplet_metrics: dict[str, float] = {}
        if "contextual_semantic_triplet" in self.negative_schemes and self.semantic_negative_mix > 0.0:
            order_weights = anchor_scalers.t().unsqueeze(2).clamp_min(0.0)
            semantic_affinity = (batch_kernels * order_weights).sum(dim=0)
            semantic_affinity = semantic_affinity / order_weights.sum(dim=0).clamp_min(1.0e-12)
            triplet, triplet_metrics = self._contextual_semantic_triplet_loss(
                z,
                semantic_affinity.detach(),
                pos_mask,
                neg_mask,
                zero,
            )
        encoder_triplet = zero
        encoder_triplet_metrics: dict[str, float] = {}
        if (
            "contextual_semantic_encoder_triplet" in self.negative_schemes
            and self.semantic_negative_mix > 0.0
            and semantic_features is not None
        ):
            order_weights = anchor_scalers.t().unsqueeze(2).clamp_min(0.0)
            semantic_affinity = (batch_kernels * order_weights).sum(dim=0)
            semantic_affinity = semantic_affinity / order_weights.sum(dim=0).clamp_min(1.0e-12)
            encoder_triplet, raw_encoder_metrics = self._contextual_semantic_triplet_loss(
                F.normalize(semantic_features, dim=-1),
                semantic_affinity.detach(),
                pos_mask,
                neg_mask,
                zero,
            )
            encoder_triplet_metrics = {
                name.replace("contextual_semantic_triplet", "contextual_semantic_encoder_triplet"): value
                for name, value in raw_encoder_metrics.items()
            }
        semantic_mixup = zero
        semantic_mixup_metrics: dict[str, float] = {}
        semantic_mixup_weight = self.semantic_negative_mix
        curriculum_semantic_mixup = "contextual_semantic_curriculum_mixup_nce" in self.negative_schemes
        stopgrad_semantic_mixup = "contextual_semantic_stopgrad_mixup_nce" in self.negative_schemes
        if curriculum_semantic_mixup:
            semantic_mixup_weight *= min(1.0, max(0.0, float(self.semantic_training_progress)))
        if (
            {
                "contextual_semantic_mixup_nce",
                "contextual_semantic_curriculum_mixup_nce",
                "contextual_semantic_stopgrad_mixup_nce",
            }
            & self.negative_schemes
            and semantic_mixup_weight > 0.0
        ):
            order_weights = anchor_scalers.t().unsqueeze(2).clamp_min(0.0)
            semantic_affinity = (batch_kernels * order_weights).sum(dim=0)
            semantic_affinity = semantic_affinity / order_weights.sum(dim=0).clamp_min(1.0e-12)
            semantic_mixup, semantic_mixup_metrics = self._contextual_semantic_mixup_nce_loss(
                z,
                semantic_affinity.detach(),
                pos_mask,
                neg_mask,
                zero,
                stop_gradient=stopgrad_semantic_mixup,
            )
            if curriculum_semantic_mixup:
                semantic_mixup_metrics["contextual_semantic_curriculum_mixup_nce_scale"] = float(
                    semantic_mixup_weight
                )
        semantic_bridge_mixup = zero
        semantic_bridge_mixup_metrics: dict[str, float] = {}
        stopgrad_bridge_mixup = (
            "contextual_semantic_bridge_stopgrad_mixup_nce" in self.negative_schemes
        )
        if (
            {
                "contextual_semantic_bridge_mixup_nce",
                "contextual_semantic_bridge_stopgrad_mixup_nce",
            }
            & self.negative_schemes
            and self.semantic_negative_mix > 0.0
        ):
            order_weights = anchor_scalers.t().unsqueeze(2).clamp_min(0.0)
            semantic_affinity = (batch_kernels * order_weights).sum(dim=0)
            semantic_affinity = semantic_affinity / order_weights.sum(dim=0).clamp_min(1.0e-12)
            semantic_bridge_mixup, semantic_bridge_mixup_metrics = (
                self._contextual_semantic_bridge_mixup_nce_loss(
                    z,
                    semantic_affinity.detach(),
                    pos_mask,
                    neg_mask,
                    zero,
                    stop_gradient=stopgrad_bridge_mixup,
                )
            )
        semantic_adaptive_margin = zero
        semantic_adaptive_margin_metrics: dict[str, float] = {}
        if "contextual_semantic_adaptive_margin" in self.negative_schemes and self.semantic_negative_mix > 0.0:
            order_weights = anchor_scalers.t().unsqueeze(2).clamp_min(0.0)
            semantic_affinity = (batch_kernels * order_weights).sum(dim=0)
            semantic_affinity = semantic_affinity / order_weights.sum(dim=0).clamp_min(1.0e-12)
            semantic_adaptive_margin, semantic_adaptive_margin_metrics = (
                self._contextual_semantic_adaptive_margin_loss(
                    z,
                    semantic_affinity.detach(),
                    neg_mask,
                    zero,
                )
            )

        semantic_logit_ranking = zero
        semantic_logit_ranking_metrics: dict[str, float] = {}
        semantic_logit_ranking_weight = self.semantic_negative_mix
        curriculum_logit_ranking = (
            "contextual_semantic_curriculum_logit_ranking" in self.negative_schemes
        )
        if curriculum_logit_ranking:
            semantic_logit_ranking_weight *= min(
                1.0,
                max(0.0, float(self.semantic_training_progress)),
            )
        if (
            {
                "contextual_semantic_logit_ranking",
                "contextual_semantic_curriculum_logit_ranking",
            }
            & self.negative_schemes
            and semantic_logit_ranking_weight > 0.0
            and class_logits is not None
        ):
            order_weights = anchor_scalers.t().unsqueeze(2).clamp_min(0.0)
            semantic_affinity = (batch_kernels * order_weights).sum(dim=0)
            semantic_affinity = semantic_affinity / order_weights.sum(dim=0).clamp_min(1.0e-12)
            semantic_logit_ranking, semantic_logit_ranking_metrics = (
                self._contextual_semantic_logit_ranking_loss(
                    class_logits,
                    y,
                    semantic_affinity.detach(),
                    pos_mask,
                    neg_mask,
                    zero,
                )
            )
            if curriculum_logit_ranking:
                semantic_logit_ranking_metrics[
                    "contextual_semantic_curriculum_logit_ranking_scale"
                ] = float(semantic_logit_ranking_weight)

        semantic_class_margin = zero
        semantic_class_margin_metrics: dict[str, float] = {}
        if (
            "contextual_semantic_class_margin" in self.negative_schemes
            and self.semantic_negative_mix > 0.0
            and class_logits is not None
        ):
            order_weights = anchor_scalers.t().unsqueeze(2).clamp_min(0.0)
            semantic_affinity = (batch_kernels * order_weights).sum(dim=0)
            semantic_affinity = semantic_affinity / order_weights.sum(dim=0).clamp_min(1.0e-12)
            semantic_class_margin, semantic_class_margin_metrics = (
                self._contextual_semantic_class_margin_loss(
                    class_logits,
                    y,
                    semantic_affinity.detach(),
                    pos_mask,
                    neg_mask,
                    zero,
                )
            )

        total = (
            contrastive
            + self.hard_margin_weight * hard_margin
            + augmented
            + self.semantic_negative_mix * triplet
            + self.semantic_negative_mix * encoder_triplet
            + semantic_mixup_weight * semantic_mixup
            + self.semantic_negative_mix * semantic_bridge_mixup
            + self.semantic_negative_mix * semantic_adaptive_margin
            + semantic_logit_ranking_weight * semantic_logit_ranking
            + self.semantic_negative_mix * semantic_class_margin
        )
        metrics = {
            "contrastive": float(contrastive.detach().cpu()),
            "hard_margin": float(hard_margin.detach().cpu()),
            "hard_pairs": hard_pair_count,
            "affinity_supervision": 0.0,
            "affinity_mean": 0.0,
        }
        if infonce_metric_orders > 0:
            for name, value in infonce_metric_sums.items():
                metrics[name] = value / float(infonce_metric_orders)
        metrics.update(aug_metrics)
        metrics.update(triplet_metrics)
        metrics.update(encoder_triplet_metrics)
        metrics.update(semantic_mixup_metrics)
        metrics.update(semantic_bridge_mixup_metrics)
        metrics.update(semantic_adaptive_margin_metrics)
        metrics.update(semantic_logit_ranking_metrics)
        metrics.update(semantic_class_margin_metrics)
        metrics.update(self.order_scalar_metrics())
        self._update_contextual_memory(z, y, ids)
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
    wl2_pair_mode: str = "ordered",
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
            features = wl2_features(graphs, h2, pair_mode=wl2_pair_mode)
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
        "wl2_pair_mode": wl2_pair_mode,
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
    augmentation_diagnostics: str = ""
    learned_1wl_scalar_mean: float = math.nan
    learned_2wl_scalar_mean: float = math.nan
    learned_order_weights_mean: str = ""
    learned_order_weights_per_fold: str = ""
    epochs_trained_mean: float = 0.0
    epochs_trained_per_fold: str = ""
    learning_curve_plot: str = ""
    confusion_matrix: str = ""
    confusion_matrix_normalized: str = ""
    oof_predictions: str = ""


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


@torch.no_grad()
def collect_predictions(model: nn.Module, loader: DataLoader, device: torch.device) -> list[dict[str, int]]:
    """Collect graph-level predictions without changing evaluation state."""

    model.eval()
    rows: list[dict[str, int]] = []
    for batch in loader:
        batch = batch.to(device)
        logits, _, _ = model(batch)
        truth = batch.y.view(-1).long()
        predicted = logits.argmax(dim=-1)
        graph_ids = getattr(batch, "graph_id", None)
        if graph_ids is None:
            graph_ids = torch.arange(int(truth.numel()), device=truth.device)
        for graph_id, true_label, predicted_label in zip(
            graph_ids.view(-1).detach().cpu().tolist(),
            truth.detach().cpu().tolist(),
            predicted.detach().cpu().tolist(),
        ):
            rows.append(
                {
                    "graph_id": int(graph_id),
                    "true_label": int(true_label),
                    "predicted_label": int(predicted_label),
                }
            )
    return rows


def write_learning_curve_csv(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _curve_mean_std(
    curves: list[list[dict[str, float]]],
    key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    max_epoch = max((len(curve) for curve in curves), default=0)
    epochs: list[int] = []
    means: list[float] = []
    stds: list[float] = []
    for epoch_idx in range(max_epoch):
        values = [
            float(curve[epoch_idx][key])
            for curve in curves
            if epoch_idx < len(curve) and key in curve[epoch_idx]
        ]
        if not values:
            continue
        epochs.append(epoch_idx + 1)
        means.append(float(np.mean(values)))
        stds.append(float(np.std(values)))
    return np.asarray(epochs), np.asarray(means), np.asarray(stds)


def plot_learning_curves(
    curves: list[list[dict[str, float]]],
    path: Path,
    *,
    title: str,
) -> None:
    if not curves:
        return
    panels = [
        ("Training objective", [("train_total_loss", "total"), ("train_ce_loss", "CE")]),
        ("Validation", [("val_loss", "loss"), ("val_acc", "accuracy")]),
        (
            "Selected disagreement",
            [
                ("disagreement_augmentation_discrepancy", "|phi(dM)-dz|"),
                ("disagreement_augmentation_loss", "calibration loss"),
            ],
        ),
        (
            "Selected distances",
            [
                ("disagreement_augmentation_metric_distance", "dM"),
                ("disagreement_augmentation_embedding_distance", "dz"),
            ],
        ),
        (
            "Selected signs",
            [
                ("disagreement_augmentation_hard_negative_fraction", "hard negative"),
                ("disagreement_augmentation_hard_positive_fraction", "hard positive"),
            ],
        ),
        (
            "Selected operations",
            [
                ("disagreement_augmentation_selected_edge_drop_fraction", "edge drop"),
                ("disagreement_augmentation_selected_edge_add_fraction", "edge add"),
                ("disagreement_augmentation_selected_node_mask_fraction", "node mask"),
                ("disagreement_augmentation_selected_feature_noise_fraction", "feature noise"),
            ],
        ),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    for ax, (panel_title, series) in zip(axes.flat, panels):
        plotted = False
        for key, label in series:
            epochs, mean, std = _curve_mean_std(curves, key)
            if epochs.size == 0:
                continue
            plotted = True
            line = ax.plot(epochs, mean, linewidth=2.0, label=label)[0]
            ax.fill_between(
                epochs,
                mean - std,
                mean + std,
                color=line.get_color(),
                alpha=0.15,
            )
        ax.set_title(panel_title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.25)
        if plotted:
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "not active", ha="center", va="center", transform=ax.transAxes)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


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
    variant = "learned_wlcl" if use_contrastive and args.affinity_mode == "learned" else "wlcl" if use_contrastive else "baseline"
    split_tests: list[float] = []
    split_vals: list[float] = []
    split_class_tests: dict[int, list[float]] = {int(label): [] for label in np.unique(labels)}
    learned_affinity_matrices: list[np.ndarray] = []
    learned_order_weights: list[list[float]] = []
    split_augmentation_metrics: list[dict[str, float]] = []
    augmentation_count_totals: dict[str, float] = {}
    split_learning_curves: list[list[dict[str, float]]] = []
    epochs_trained_per_fold: list[int] = []
    learning_curve_paths: list[str] = []
    oof_prediction_rows: list[dict[str, int]] = []
    experiment_tag = safe_name(str(getattr(args, "experiment_tag", "default")))
    curve_dir = out_dir / "learning_curves"
    start = time.time()

    node_add_schemes = {
        "node_addition_hard_negative",
        "cross_class_node_addition_hard_negative",
    }
    active_node_add_schemes = node_add_schemes.intersection(
        getattr(args, "negative_schemes", [])
    )
    validation_alignment_enabled = bool(
        use_contrastive
        and active_node_add_schemes
        and getattr(args, "node_add_validation_gradient_alignment", False)
    )
    if validation_alignment_enabled and (
        int(getattr(args, "cv_folds", 0)) <= 2
        or str(getattr(args, "cv_protocol", "nested")) != "nested"
    ):
        raise ValueError(
            "node-add validation-gradient alignment requires nested CV with at least 3 folds "
            "so validation and test graphs remain disjoint"
        )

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
        node_add_sampling_table = None
        class_pair_wl_separability = None
        self_node_add_active = (
            "node_addition_hard_negative" in active_node_add_schemes
            and float(getattr(args, "node_add_hard_negative_weight", 0.0)) > 0.0
        )
        cross_class_node_add_active = (
            "cross_class_node_addition_hard_negative" in active_node_add_schemes
            and float(getattr(args, "cross_class_node_add_hard_negative_weight", 0.0))
            > 0.0
        )
        if (
            use_contrastive
            and (self_node_add_active or cross_class_node_add_active)
        ):
            # Fold-local construction prevents validation/test graph labels or
            # their node-label frequencies from entering the sampler.
            node_add_sampling_table = build_node_label_sampling_table(
                [data_list[i] for i in train_idx],
                class_bias=float(getattr(args, "node_add_class_label_bias", 0.8)),
            )
            if cross_class_node_add_active:
                class_pair_wl_separability = build_class_pair_wl_separability(
                    kernels_tensor[:2],
                    torch.as_tensor(labels, dtype=torch.long, device=device),
                    train_idx,
                )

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
                learn_order_scalars=getattr(args, "learn_order_scalars", False),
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
                semantic_negative_k=getattr(args, "semantic_negative_k", 4),
                semantic_negative_bandwidth=getattr(args, "semantic_negative_bandwidth", 0.5),
                semantic_negative_max_overshoot=getattr(args, "semantic_negative_max_overshoot", 0.0),
                semantic_negative_mix=getattr(args, "semantic_negative_mix", 0.5),
                semantic_negative_temperature=getattr(args, "semantic_negative_temperature", 0.2),
                semantic_logit_margin=getattr(args, "semantic_logit_margin", 0.2),
                semantic_negative_std_scale=getattr(args, "semantic_negative_std_scale", 1.0),
                semantic_negative_min_gap=getattr(args, "semantic_negative_min_gap", 0.0),
                semantic_bridge_alpha=getattr(args, "semantic_bridge_alpha", 0.75),
                semantic_positive_quantile=getattr(args, "semantic_positive_quantile", 0.25),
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
        base_hard_negative_noise_weight = getattr(args, "hard_negative_noise_weight", 0.2)

        best_val = -1.0
        best_test = 0.0
        best_test_per_class: dict[int, float] = {}
        best_test_predictions: list[dict[str, int]] = []
        best_order_weights: list[float] | None = None
        epochs_without_improvement = 0
        fold_curve: list[dict[str, float]] = []
        curve_path = curve_dir / (
            f"{safe_name(dataset_name)}_{model_type}_{variant}_{experiment_tag}_fold{split + 1}.csv"
        )
        for epoch in range(1, args.epochs + 1):
            model.train()
            epoch_wl_metric_sums: dict[str, float] = {}
            epoch_wl_metric_count = 0
            epoch_train_examples = 0
            epoch_train_ce_sum = 0.0
            epoch_train_total_sum = 0.0
            if use_contrastive and contrastive_loss is not None:
                contrastive_loss.semantic_training_progress = float(epoch) / float(max(1, args.epochs))
                warmup_epochs = max(0, int(getattr(args, "negative_weight_warmup_epochs", 0)))
                start_scale = max(0.0, float(getattr(args, "negative_weight_start_scale", 1.0)))
                if warmup_epochs > 0:
                    progress = min(1.0, float(epoch) / float(warmup_epochs))
                    scale = start_scale + (1.0 - start_scale) * progress
                else:
                    scale = 1.0
                contrastive_loss.projected_negative_weight = base_projected_negative_weight * scale
                contrastive_loss.hard_negative_noise_weight = base_hard_negative_noise_weight * scale
            validation_gradient_reference = None
            if validation_alignment_enabled:
                # Refresh one stable, full-validation CE gradient per epoch.
                # It is detached and used only as a direction for candidate
                # filtering; test graphs are never consulted.
                validation_gradient_reference = compute_validation_gradient_reference(
                    model,
                    val_loader,
                    device=device,
                    scope=str(getattr(args, "node_add_validation_gradient_scope", "encoder")),
                )
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                logits, z, graph_features = model(batch)
                y = batch.y.view(-1).long()
                ce_loss = F.cross_entropy(logits, y)
                loss = ce_loss
                if use_contrastive and contrastive_loss is not None:
                    wl_loss, wl_metrics = contrastive_loss(
                        z,
                        y,
                        batch.matrix_id,
                        class_logits=logits,
                        semantic_features=graph_features,
                    )
                    for metric_name, metric_value in wl_metrics.items():
                        if metric_name == "contrastive" or metric_value != 0.0:
                            epoch_wl_metric_sums[metric_name] = epoch_wl_metric_sums.get(metric_name, 0.0) + float(metric_value)
                    epoch_wl_metric_count += 1
                    loss = loss + args.contrastive_weight * wl_loss
                    if (
                        "disagreement_augmentation" in getattr(args, "negative_schemes", [])
                        and float(getattr(args, "disagreement_weight", 0.0)) > 0.0
                    ):
                        disagreement_loss, disagreement_metrics = disagreement_augmentation_loss(
                            model,
                            batch,
                            z,
                            num_candidates=int(getattr(args, "disagreement_candidates", 8)),
                            min_strength=float(getattr(args, "disagreement_min_strength", 0.05)),
                            max_strength=float(getattr(args, "disagreement_max_strength", 0.35)),
                            metric_temperature=float(getattr(args, "disagreement_metric_tau", 0.5)),
                        )
                        loss = loss + float(getattr(args, "disagreement_weight", 0.1)) * disagreement_loss
                        for metric_name, metric_value in disagreement_metrics.items():
                            epoch_wl_metric_sums[metric_name] = (
                                epoch_wl_metric_sums.get(metric_name, 0.0) + float(metric_value)
                            )
                            if metric_name.endswith(("_count", "_sum")):
                                augmentation_count_totals[metric_name] = (
                                    augmentation_count_totals.get(metric_name, 0.0) + float(metric_value)
                                )
                    if (
                        "node_addition_hard_negative" in getattr(args, "negative_schemes", [])
                        and node_add_sampling_table is not None
                        and float(getattr(args, "node_add_hard_negative_weight", 0.0)) > 0.0
                    ):
                        effective_class_scalers = contrastive_loss.effective_class_scalers().detach()
                        # Eligibility remains based on the precomputed class
                        # informativeness; 1-WL/2-WL candidate aggregation uses
                        # this dataset model's two learned order scalars.
                        class_informativeness = class_scalers_tensor.max(dim=1).values
                        node_add_loss, node_add_metrics = node_addition_hard_negative_loss(
                            model,
                            batch,
                            z,
                            sampling_table=node_add_sampling_table,
                            class_informativeness=class_informativeness,
                            class_wl_scalers=effective_class_scalers,
                            informative_threshold=float(
                                getattr(args, "node_add_informative_threshold", 0.05)
                            ),
                            edge_ratio=float(getattr(args, "node_add_edge_ratio", 0.1)),
                            num_candidates=int(getattr(args, "node_add_candidates", 4)),
                            wl_iterations=int(getattr(args, "node_add_wl_iterations", 3)),
                            wl2_iterations=int(getattr(args, "node_add_wl2_iterations", 1)),
                            wl2_pair_mode=getattr(args, "wl2_pair_mode", "ordered"),
                            max_wl_candidates_per_anchor=int(
                                getattr(args, "node_add_max_wl_candidates_per_anchor", 0)
                            ),
                            max_wl_anchors_per_batch=int(
                                getattr(args, "node_add_max_wl_anchors_per_batch", 0)
                            ),
                            minimum_embedding_similarity=float(
                                getattr(args, "node_add_min_embedding_similarity", 0.5)
                            ),
                            minimum_wl_dissimilarity=float(
                                getattr(args, "node_add_min_wl_dissimilarity", 0.2)
                            ),
                            negative_margin=float(getattr(args, "node_add_negative_margin", 0.2)),
                            temperature=float(getattr(args, "node_add_temperature", 0.1)),
                            validation_gradient_reference=validation_gradient_reference,
                            validation_gradient_threshold=float(
                                getattr(args, "node_add_validation_gradient_threshold", 0.0)
                            ),
                        )
                        loss = loss + float(
                            getattr(args, "node_add_hard_negative_weight", 0.05)
                        ) * node_add_loss
                        for metric_name, metric_value in node_add_metrics.items():
                            epoch_wl_metric_sums[metric_name] = (
                                epoch_wl_metric_sums.get(metric_name, 0.0) + float(metric_value)
                            )
                            if metric_name.endswith(("_count", "_sum")):
                                augmentation_count_totals[metric_name] = (
                                    augmentation_count_totals.get(metric_name, 0.0)
                                    + float(metric_value)
                                )
                    if (
                        "cross_class_node_addition_hard_negative"
                        in getattr(args, "negative_schemes", [])
                        and node_add_sampling_table is not None
                        and class_pair_wl_separability is not None
                        and float(
                            getattr(args, "cross_class_node_add_hard_negative_weight", 0.0)
                        )
                        > 0.0
                    ):
                        cross_class_loss, cross_class_metrics = (
                            cross_class_node_addition_hard_negative_loss(
                                model,
                                batch,
                                z,
                                sampling_table=node_add_sampling_table,
                                class_pair_wl_separability=class_pair_wl_separability,
                                informative_threshold=float(
                                    getattr(args, "node_add_informative_threshold", 0.05)
                                ),
                                edge_ratio=float(getattr(args, "node_add_edge_ratio", 0.1)),
                                num_candidates=int(getattr(args, "node_add_candidates", 4)),
                                wl_iterations=int(
                                    getattr(args, "node_add_wl_iterations", 3)
                                ),
                                wl2_iterations=int(
                                    getattr(args, "node_add_wl2_iterations", 1)
                                ),
                                wl2_pair_mode=getattr(args, "wl2_pair_mode", "ordered"),
                                max_wl_candidates_per_anchor=int(
                                    getattr(
                                        args,
                                        "node_add_max_wl_candidates_per_anchor",
                                        0,
                                    )
                                ),
                                max_wl_anchors_per_batch=int(
                                    getattr(args, "node_add_max_wl_anchors_per_batch", 0)
                                ),
                                minimum_embedding_similarity=float(
                                    getattr(args, "node_add_min_embedding_similarity", 0.5)
                                ),
                                minimum_target_wl_similarity=float(
                                    getattr(
                                        args,
                                        "cross_class_node_add_min_target_wl_similarity",
                                        0.4,
                                    )
                                ),
                                minimum_anchor_wl_dissimilarity=float(
                                    getattr(args, "node_add_min_wl_dissimilarity", 0.2)
                                ),
                                minimum_target_wl_advantage=float(
                                    getattr(
                                        args,
                                        "cross_class_node_add_min_wl_advantage",
                                        0.0,
                                    )
                                ),
                                negative_margin=float(
                                    getattr(args, "node_add_negative_margin", 0.2)
                                ),
                                temperature=float(
                                    getattr(args, "node_add_temperature", 0.1)
                                ),
                                validation_gradient_reference=validation_gradient_reference,
                                validation_gradient_threshold=float(
                                    getattr(
                                        args,
                                        "node_add_validation_gradient_threshold",
                                        0.0,
                                    )
                                ),
                            )
                        )
                        loss = loss + float(
                            getattr(args, "cross_class_node_add_hard_negative_weight", 0.05)
                        ) * cross_class_loss
                        for metric_name, metric_value in cross_class_metrics.items():
                            epoch_wl_metric_sums[metric_name] = (
                                epoch_wl_metric_sums.get(metric_name, 0.0)
                                + float(metric_value)
                            )
                            if metric_name.endswith(("_count", "_sum")):
                                augmentation_count_totals[metric_name] = (
                                    augmentation_count_totals.get(metric_name, 0.0)
                                    + float(metric_value)
                                )
                batch_examples = int(y.numel())
                epoch_train_examples += batch_examples
                epoch_train_ce_sum += float(ce_loss.detach().cpu()) * batch_examples
                epoch_train_total_sum += float(loss.detach().cpu()) * batch_examples
                loss.backward()
                optimizer.step()

            val_acc, val_loss, _ = evaluate(model, val_loader, device)
            early_stopping_delta = max(0.0, float(getattr(args, "early_stopping_min_delta", 0.0)))
            strict_improvement = val_acc > best_val + early_stopping_delta
            selection_improvement = val_acc >= best_val
            if selection_improvement:
                test_acc, _, test_per_class = evaluate(model, test_loader, device)
                best_val = val_acc
                best_test = test_acc
                best_test_per_class = test_per_class
                best_test_predictions = collect_predictions(model, test_loader, device)
                if contrastive_loss is not None and contrastive_loss.order_scalar_logits is not None:
                    best_order_weights = (
                        contrastive_loss.order_scalar_weights().detach().cpu().tolist()
                    )
                if args.save_models:
                    model_path = out_dir / f"{safe_name(dataset_name)}_{model_type}_{'wlcl' if use_contrastive else 'baseline'}_split{split}.pt"
                    torch.save(model.state_dict(), model_path)
            if strict_improvement:
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            curve_row: dict[str, float] = {
                "epoch": float(epoch),
                "train_ce_loss": epoch_train_ce_sum / float(max(1, epoch_train_examples)),
                "train_total_loss": epoch_train_total_sum / float(max(1, epoch_train_examples)),
                "val_acc": float(val_acc),
                "val_loss": float(val_loss),
                "best_val_acc": float(best_val),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "epochs_without_improvement": float(epochs_without_improvement),
            }
            if epoch_wl_metric_count > 0:
                for name, value in epoch_wl_metric_sums.items():
                    curve_row[name] = (
                        float(value)
                        if name.endswith(("_count", "_sum"))
                        else float(value) / float(epoch_wl_metric_count)
                    )
            fold_curve.append(curve_row)
            if getattr(args, "save_learning_curves", False):
                write_learning_curve_csv(curve_path, fold_curve)
            scheduler.step()

            patience = max(0, int(getattr(args, "early_stopping_patience", 0)))
            minimum_epochs = max(0, int(getattr(args, "early_stopping_min_epochs", 0)))
            if patience > 0 and epoch >= minimum_epochs and epochs_without_improvement >= patience:
                print(
                    f"{dataset_name}/{model_type}/{variant} fold {split + 1}: "
                    f"early stop at epoch {epoch}; best_val={best_val:.4f}",
                    flush=True,
                )
                break

        split_learning_curves.append(fold_curve)
        epochs_trained_per_fold.append(len(fold_curve))
        if getattr(args, "save_learning_curves", False):
            learning_curve_paths.append(str(curve_path))

        if use_contrastive and contrastive_loss is not None and epoch_wl_metric_count > 0:
            fold_augmentation_metrics = {
                name: value / epoch_wl_metric_count
                for name, value in epoch_wl_metric_sums.items()
                if name.startswith(
                    (
                        "disagreement_augmentation_",
                        "node_add_hard_negative_",
                        "cross_class_node_add_hard_negative_",
                    )
                )
                and not name.endswith(("_count", "_sum"))
            }
            if fold_augmentation_metrics:
                split_augmentation_metrics.append(fold_augmentation_metrics)
            tracked_metrics = [
                "contrastive",
                *sorted(name for name in epoch_wl_metric_sums if name != "contrastive"),
            ]
            metric_summary = ", ".join(
                f"{name}={epoch_wl_metric_sums[name] if name.endswith('_count') else epoch_wl_metric_sums[name] / epoch_wl_metric_count:.4g}"
                for name in tracked_metrics[:12]
            )
            print(
                f"{dataset_name}/{model_type}/"
                f"{'learned_wlcl' if args.affinity_mode == 'learned' else 'wlcl'} "
                f"fold {split + 1} final_epoch_metrics: {metric_summary}",
                flush=True,
            )

        split_vals.append(best_val)
        split_tests.append(best_test)
        for prediction in best_test_predictions:
            oof_prediction_rows.append({**prediction, "fold": int(split)})
        for label in split_class_tests:
            split_class_tests[label].append(float(best_test_per_class.get(label, math.nan)))
        if use_contrastive and contrastive_loss is not None and args.affinity_mode == "learned":
            full_affinity = contrastive_loss.full_affinity()
            if full_affinity is not None:
                learned_affinity_matrices.append(full_affinity.detach().cpu().numpy())
        if (
            use_contrastive
            and contrastive_loss is not None
            and contrastive_loss.order_scalar_logits is not None
        ):
            learned_order_weights.append(
                best_order_weights
                if best_order_weights is not None
                else contrastive_loss.order_scalar_weights().detach().cpu().tolist()
            )
        print(
            f"{dataset_name}/{model_type}/"
            f"{'learned_wlcl' if use_contrastive and args.affinity_mode == 'learned' else 'wlcl' if use_contrastive else 'baseline'} "
            f"fold {split + 1}/{args.cv_folds if args.cv_folds > 1 else len(splits)}: "
            f"best_val={best_val:.4f}, test_at_best_val={best_test:.4f}",
            flush=True,
        )

    elapsed = time.time() - start
    learning_curve_plot = ""
    if getattr(args, "save_learning_curves", False) and split_learning_curves:
        plot_path = curve_dir / (
            f"{safe_name(dataset_name)}_{model_type}_{variant}_{experiment_tag}_mean_std.png"
        )
        plot_learning_curves(
            split_learning_curves,
            plot_path,
            title=f"{dataset_name} / {model_type} / {variant} / {experiment_tag}",
        )
        learning_curve_plot = str(plot_path)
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

    if use_contrastive and learned_order_weights:
        metadata_path = Path(wl_bundle["metadata"])
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["learned_order_scalars"] = {
            "dataset": dataset_name,
            "parameterization": "independent_sigmoid",
            "range": [0.0, 1.0],
            "sum_constraint": None,
            "order_names": [f"{index + 1}-WL" for index in range(len(learned_order_weights[0]))],
            "initial_weights": [1.0 / len(learned_order_weights[0])] * len(learned_order_weights[0]),
            "fold_weights_at_best_validation_epoch": learned_order_weights,
            "mean_weights": np.mean(np.asarray(learned_order_weights), axis=0).tolist(),
            "loss_scaler": "learned_order_weight[order]",
            "cv_note": "each fold trains its own scalar pair; values are selected at that fold's best validation epoch; mean_weights is the dataset-level CV summary",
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
    augmentation_diagnostics: dict[str, float] = {}
    for name in sorted({key for row in split_augmentation_metrics for key in row}):
        values = [row[name] for row in split_augmentation_metrics if name in row]
        augmentation_diagnostics[name] = float(np.mean(values))
    augmentation_diagnostics.update(
        {name: float(value) for name, value in sorted(augmentation_count_totals.items())}
    )
    mean_order_weights: list[float] = []
    if learned_order_weights:
        mean_order_weights = np.mean(np.asarray(learned_order_weights), axis=0).tolist()
        for order_index, weight in enumerate(mean_order_weights, start=1):
            augmentation_diagnostics[f"learned_order_weight_{order_index}wl"] = float(weight)
    selected_total = augmentation_count_totals.get("disagreement_augmentation_selected_count", 0.0)
    if selected_total > 0:
        for sign in ("hard_negative", "hard_positive", "tie"):
            count = augmentation_count_totals.get(f"disagreement_augmentation_{sign}_count", 0.0)
            augmentation_diagnostics[f"disagreement_augmentation_{sign}_fraction_total"] = float(
                count / selected_total
            )
    generated_total = augmentation_count_totals.get("disagreement_augmentation_generated_count", 0.0)
    augmentation_diagnostics["disagreement_augmentation_candidate_to_selected_ratio"] = float(
        generated_total / selected_total if selected_total > 0 else 0.0
    )
    node_add_selected = augmentation_count_totals.get("node_add_hard_negative_selected_count", 0.0)
    node_add_pre_alignment_selected = augmentation_count_totals.get(
        "node_add_hard_negative_pre_alignment_selected_count", 0.0
    )
    node_add_generated = augmentation_count_totals.get("node_add_hard_negative_generated_count", 0.0)
    node_add_eligible = augmentation_count_totals.get("node_add_hard_negative_eligible_anchor_count", 0.0)
    augmentation_diagnostics["node_add_hard_negative_candidate_to_selected_ratio"] = float(
        node_add_generated / node_add_selected if node_add_selected > 0 else 0.0
    )
    augmentation_diagnostics["node_add_hard_negative_acceptance_rate"] = float(
        node_add_selected / node_add_eligible if node_add_eligible > 0 else 0.0
    )
    augmentation_diagnostics["node_add_hard_negative_pre_alignment_acceptance_rate"] = float(
        node_add_pre_alignment_selected / node_add_eligible if node_add_eligible > 0 else 0.0
    )
    augmentation_diagnostics["node_add_hard_negative_alignment_retention_rate"] = float(
        node_add_selected / node_add_pre_alignment_selected
        if node_add_pre_alignment_selected > 0
        else 0.0
    )
    node_add_positive_alignment = augmentation_count_totals.get(
        "node_add_hard_negative_positive_alignment_count", 0.0
    )
    augmentation_diagnostics["node_add_hard_negative_positive_alignment_rate"] = float(
        node_add_positive_alignment / node_add_pre_alignment_selected
        if node_add_pre_alignment_selected > 0
        else 0.0
    )
    cross_prefix = "cross_class_node_add_hard_negative_"
    cross_selected = augmentation_count_totals.get(cross_prefix + "selected_count", 0.0)
    cross_pre_alignment_selected = augmentation_count_totals.get(
        cross_prefix + "pre_alignment_selected_count", 0.0
    )
    cross_generated = augmentation_count_totals.get(cross_prefix + "generated_count", 0.0)
    cross_eligible = augmentation_count_totals.get(cross_prefix + "eligible_anchor_count", 0.0)
    augmentation_diagnostics[cross_prefix + "candidate_to_selected_ratio"] = float(
        cross_generated / cross_selected if cross_selected > 0 else 0.0
    )
    augmentation_diagnostics[cross_prefix + "acceptance_rate"] = float(
        cross_selected / cross_eligible if cross_eligible > 0 else 0.0
    )
    augmentation_diagnostics[cross_prefix + "pre_alignment_acceptance_rate"] = float(
        cross_pre_alignment_selected / cross_eligible if cross_eligible > 0 else 0.0
    )
    augmentation_diagnostics[cross_prefix + "alignment_retention_rate"] = float(
        cross_selected / cross_pre_alignment_selected
        if cross_pre_alignment_selected > 0
        else 0.0
    )
    cross_positive_alignment = augmentation_count_totals.get(
        cross_prefix + "positive_alignment_count", 0.0
    )
    augmentation_diagnostics[cross_prefix + "positive_alignment_rate"] = float(
        cross_positive_alignment / cross_pre_alignment_selected
        if cross_pre_alignment_selected > 0
        else 0.0
    )
    for metric_suffix in (
        "embedding_similarity",
        "target_wl_similarity",
        "anchor_wl_dissimilarity",
        "target_wl_advantage",
    ):
        metric_sum = augmentation_count_totals.get(
            cross_prefix + "accepted_" + metric_suffix + "_sum", 0.0
        )
        augmentation_diagnostics[
            cross_prefix + "accepted_" + metric_suffix + "_mean"
        ] = float(metric_sum / cross_selected if cross_selected > 0 else 0.0)

    classes = sorted(int(label) for label in np.unique(labels))
    class_to_position = {label: position for position, label in enumerate(classes)}
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    for row in oof_prediction_rows:
        confusion[
            class_to_position[int(row["true_label"])],
            class_to_position[int(row["predicted_label"])],
        ] += 1
    row_totals = confusion.sum(axis=1, keepdims=True)
    confusion_normalized = np.divide(
        confusion,
        row_totals,
        out=np.zeros_like(confusion, dtype=np.float64),
        where=row_totals > 0,
    )
    prediction_dir = out_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = prediction_dir / (
        f"{safe_name(dataset_name)}_{model_type}_{variant}_{experiment_tag}_oof.csv"
    )
    with prediction_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["graph_id", "fold", "true_label", "predicted_label"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(sorted(oof_prediction_rows, key=lambda item: int(item["graph_id"])))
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
        augmentation_diagnostics=json.dumps(augmentation_diagnostics, sort_keys=True),
        learned_1wl_scalar_mean=float(mean_order_weights[0]) if mean_order_weights else math.nan,
        learned_2wl_scalar_mean=float(mean_order_weights[1]) if len(mean_order_weights) > 1 else math.nan,
        learned_order_weights_mean=json.dumps(mean_order_weights),
        learned_order_weights_per_fold=json.dumps(learned_order_weights),
        epochs_trained_mean=float(np.mean(epochs_trained_per_fold)) if epochs_trained_per_fold else 0.0,
        epochs_trained_per_fold=json.dumps(epochs_trained_per_fold),
        learning_curve_plot=learning_curve_plot,
        confusion_matrix=json.dumps({"classes": classes, "matrix": confusion.tolist()}),
        confusion_matrix_normalized=json.dumps(
            {"classes": classes, "matrix": confusion_normalized.tolist()}
        ),
        oof_predictions=str(prediction_path),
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
            "P^+_{i,k} = {j != i: y_j=y_i, valid}",
            "q_{i,j,k} = exp(K_k(i,j) / tau_wl) / sum_{p in P^+_{i,k}} exp(K_k(i,p) / tau_wl)",
            "L_{i,k} = - sum_{j in P^+_{i,k}} q_{i,j,k} log softmax((z_i dot z_j) / tau)_j",
            "```",
            "Every valid same-label pair remains in the positive target and InfoNCE denominator.",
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
    parser.add_argument("--wl2-pair-mode", choices=["ordered", "unordered"], default="ordered")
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
            "stable_filtered_hard_noise",
            "contextual_semihard_noise",
            "contextual_bandpass_noise",
            "contextual_infonce_topk",
            "contextual_infonce_bandpass",
            "contextual_infonce_positive_band",
            "contextual_infonce_adaptive_band",
            "contextual_infonce_lcb_band",
            "contextual_infonce_lcb_consistent",
            "contextual_infonce_quantile_consistent",
            "contextual_infonce_curriculum_band",
            "contextual_infonce_adaptive_sparse",
            "contextual_infonce_lcb_sparse",
            "contextual_infonce_lcb_sparse_consistent",
            "contextual_infonce_lcb_kernel_consistent",
            "contextual_semantic_triplet",
            "contextual_semantic_mixup_nce",
            "contextual_semantic_curriculum_mixup_nce",
            "contextual_semantic_stopgrad_mixup_nce",
            "contextual_semantic_bridge_mixup_nce",
            "contextual_semantic_bridge_stopgrad_mixup_nce",
            "contextual_semantic_adaptive_margin",
            "contextual_semantic_logit_ranking",
            "contextual_semantic_curriculum_logit_ranking",
            "contextual_semantic_class_margin",
            "contextual_semantic_encoder_triplet",
            "contextual_infonce_positive_strata",
            "contextual_infonce_false_negative_suppression",
            "contextual_infonce_density_ratio",
            "contextual_infonce_debiased_ratio",
            "contextual_infonce_consistent_debiased",
            "contextual_progcl_absolute_weight",
            "contextual_progcl_relative_weight",
            "contextual_infonce_importance",
            "contextual_infonce_bandpass_importance",
            "contextual_infonce_reliable_importance",
            "contextual_infonce_stratified_hard",
            "contextual_infonce_stratified_bandpass",
            "contextual_infonce_stratified_reliable",
            "contextual_memory_topk",
            "contextual_memory_bandpass",
            "contextual_memory_reliable",
            "dimdrop_noise",
            "projected_hard_noise",
            "filtered_random_noise",
            "dimdrop_projected_noise",
            "adaptive_dim_projected_noise",
            "prototype_guarded_adaptive_dim_projected_noise",
            "balanced_hard_mixup",
            "prototype_margin",
            "compact_prototype_margin",
            "positive_prototype_compactness",
            "prototype_nce",
            "balanced_prototype_nce",
            "contextual_negative_prototype_nce",
            "ambiguous_hard_filter",
            "negative_uniformity",
            "anchor_negative_uniformity",
            "gated_anchor_negative_uniformity",
            "stable_gated_anchor_negative_uniformity",
            "thresholded_stable_gated_anchor_negative_uniformity",
            "stratified_stable_gated_anchor_negative_uniformity",
            "supervised_supcon",
            "reliable_negative_separation",
            "debiased_negative_uniformity",
            "prototype_reliable_uniformity",
            "safe_negative_uniformity",
            "ranked_negative_margin",
            "gated_ranked_negative_margin",
            "curriculum_diverse_negative_margin",
            "stable_anchor_negative_margin",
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
    parser.add_argument("--semantic-negative-k", type=int, default=4)
    parser.add_argument("--semantic-negative-bandwidth", type=float, default=0.5)
    parser.add_argument("--semantic-negative-max-overshoot", type=float, default=0.0)
    parser.add_argument("--semantic-negative-mix", type=float, default=0.5)
    parser.add_argument("--semantic-negative-temperature", type=float, default=0.2)
    parser.add_argument("--semantic-logit-margin", type=float, default=0.2)
    parser.add_argument("--semantic-negative-std-scale", type=float, default=1.0)
    parser.add_argument("--semantic-negative-min-gap", type=float, default=0.0)
    parser.add_argument("--semantic-bridge-alpha", type=float, default=0.75)
    parser.add_argument("--semantic-positive-quantile", type=float, default=0.25)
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
                    wl2_pair_mode=args.wl2_pair_mode,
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
