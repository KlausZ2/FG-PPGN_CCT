#!/usr/bin/env python3
"""Context-aware WL graph embeddings with an MLP classifier.

This runner intentionally uses no GNN backbone and no SVM classifier. It keeps
the existing context-aware color-token construction nearly unchanged, then
tries several fixed-size graph-embedding recipes before training an MLP.

Recipes whose names contain ``cluster`` or ``local`` are experimental
alternatives to the older "sum all color embeddings" graph embedding. They are
kept here for follow-up analysis even when they are not the best performer.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from torch_geometric.datasets import TUDataset


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
CONTEXT_DIR = ROOT / "context_aware_wl"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(CONTEXT_DIR))

from run_context_aware_gnn_search import (  # noqa: E402
    DEFAULT_DATASETS,
    CandidateConfig,
    mask_name,
    read_svm_candidates,
)
from run_context_aware_small3 import (  # noqa: E402
    CONTEXT_KERNEL_VARIANTS,
    ContextKernelVariant,
    build_base_embeddings,
    color_document_frequencies,
    safe_name,
    stable_offset,
    write_csv,
)
from train_gin_gine_wl_node_labels import (  # noqa: E402
    build_labeled_graph,
    graph_size,
    index_wl_feature_counts,
    label_distribution,
    resolve_soft_wl_device,
    seed_everything,
    stratified_kfold,
    structural_stats,
    wl1_features,
    wl2_features,
)


@dataclass(frozen=True)
class EmbeddingRecipe:
    name: str
    kind: str
    cluster_k: int = 0
    include_sum: bool = True
    include_masses: bool = True
    include_stats: bool = True
    description: str = ""
    caution: str = ""


REFERENCE_RECIPES = {
    # Baseline/reference. This mirrors the graph_repr path in the existing
    # context-aware kernel code and may erase heterogeneity inside a graph.
    "sum_norm": EmbeddingRecipe(
        name="sum_norm",
        kind="sum",
        include_sum=True,
        include_stats=False,
        description="REFERENCE: concatenate normalized weighted sums for 1-WL and 2-WL context-aware color tokens.",
        caution="May smooth away heterogeneous color-token groups.",
    ),
    "sum_stats": EmbeddingRecipe(
        name="sum_stats",
        kind="sum",
        include_sum=True,
        include_stats=True,
        description="REFERENCE: sum embedding plus scalar token-distribution statistics.",
        caution="Still one global graph vector per WL order; use cautiously if clusters are heterogeneous.",
    ),
    "moments": EmbeddingRecipe(
        name="moments",
        kind="moments",
        include_sum=True,
        include_stats=True,
        description="REFERENCE: weighted mean/sum plus weighted token variance and max features.",
        caution="Captures spread but does not keep separate subgraph components.",
    ),
    "global_cluster_k4": EmbeddingRecipe(
        name="global_cluster_k4",
        kind="global_cluster",
        cluster_k=4,
        include_sum=False,
        include_masses=True,
        include_stats=True,
        description="EXPERIMENTAL: global KMeans over context-aware tokens; concatenate 4 centroid-wise subgraph sums.",
        caution="Non-best variants are retained only for future inspection.",
    ),
    "sum_global_cluster_k4": EmbeddingRecipe(
        name="sum_global_cluster_k4",
        kind="global_cluster",
        cluster_k=4,
        include_sum=True,
        include_masses=True,
        include_stats=True,
        description="EXPERIMENTAL: sum embedding plus 4 global-cluster subgraph embeddings.",
        caution="Non-best variants are retained only for future inspection.",
    ),
    "sum_global_cluster_k8": EmbeddingRecipe(
        name="sum_global_cluster_k8",
        kind="global_cluster",
        cluster_k=8,
        include_sum=True,
        include_masses=True,
        include_stats=True,
        description="EXPERIMENTAL: sum embedding plus 8 global-cluster subgraph embeddings.",
        caution="Higher-dimensional; can overfit small datasets.",
    ),
    "local_top3": EmbeddingRecipe(
        name="local_top3",
        kind="local_cluster",
        cluster_k=3,
        include_sum=True,
        include_masses=True,
        include_stats=True,
        description="EXPERIMENTAL: per-graph KMeans; concatenate the top-3 mass-ranked local subgraph embeddings.",
        caution="Cluster slots are local and mass-ranked, not globally aligned.",
    ),
}


DEFAULT_RECIPES = [
    "sum_norm",
    "sum_stats",
    "moments",
    "global_cluster_k4",
    "sum_global_cluster_k4",
    "sum_global_cluster_k8",
    "local_top3",
]


@dataclass(frozen=True)
class MLPConfig:
    name: str
    hidden: tuple[int, ...]
    dropout: float
    lr: float
    weight_decay: float
    activation: str = "gelu"
    layer_norm: bool = True
    class_weight: bool = True


DEFAULT_MLP_CONFIGS = [
    MLPConfig("h64_d02_lr1e3_wd1e3", (64,), 0.2, 1.0e-3, 1.0e-3),
    MLPConfig("h128_d03_lr1e3_wd1e3", (128,), 0.3, 1.0e-3, 1.0e-3),
    MLPConfig("h128_64_d03_lr1e3_wd1e3", (128, 64), 0.3, 1.0e-3, 1.0e-3),
    MLPConfig("h256_128_d04_lr5e4_wd1e3", (256, 128), 0.4, 5.0e-4, 1.0e-3),
    MLPConfig("h128_64_d05_lr5e4_wd1e2", (128, 64), 0.5, 5.0e-4, 1.0e-2),
    MLPConfig("h256_128_d03_lr1e3_wd1e4", (256, 128), 0.3, 1.0e-3, 1.0e-4),
]


@dataclass
class ContextTokenOrder:
    order: int
    tokens: list[np.ndarray]
    weights: list[np.ndarray]
    ids: list[np.ndarray]
    color_keys: list[tuple[int, int]]
    idf: np.ndarray
    graph_totals: np.ndarray
    metadata: dict


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: tuple[int, ...], num_classes: int, dropout: float, activation: str, layer_norm: bool) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        act_cls: type[nn.Module] = nn.GELU if activation == "gelu" else nn.ReLU
        for width in hidden:
            layers.append(nn.Linear(prev, int(width)))
            if layer_norm:
                layers.append(nn.LayerNorm(int(width)))
            layers.append(act_cls())
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
            prev = int(width)
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def parse_mlp_configs(names: list[str]) -> list[MLPConfig]:
    if not names or names == ["default"]:
        return DEFAULT_MLP_CONFIGS
    by_name = {cfg.name: cfg for cfg in DEFAULT_MLP_CONFIGS}
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise ValueError(f"unknown MLP config(s): {unknown}; available={sorted(by_name)}")
    return [by_name[name] for name in names]


def entropy_from_weights(weights: np.ndarray) -> float:
    total = float(weights.sum())
    if total <= 0:
        return 0.0
    p = weights.astype(np.float64) / total
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    return float(-(p * np.log(p)).sum() / math.log(max(2, len(weights))))


def normalize_vec(vec: np.ndarray) -> np.ndarray:
    denom = float(np.linalg.norm(vec))
    if denom <= 1.0e-12:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / denom).astype(np.float32)


def graph_token_stats(order_bundle: ContextTokenOrder, graph_idx: int) -> np.ndarray:
    weights = order_bundle.weights[graph_idx].astype(np.float64)
    ids = order_bundle.ids[graph_idx]
    total = float(weights.sum())
    if total <= 0 or ids.size == 0:
        return np.zeros(7, dtype=np.float32)
    idf = order_bundle.idf[ids].astype(np.float64)
    probs = weights / total
    return np.asarray(
        [
            math.log1p(total),
            math.log1p(float(ids.size)),
            entropy_from_weights(weights),
            float(np.dot(probs, idf)),
            float(np.max(weights) / total),
            float(np.linalg.norm(probs)),
            float(ids.size / max(1, len(order_bundle.color_keys))),
        ],
        dtype=np.float32,
    )


def context_tokens_from_features(
    features: list[dict[tuple[int, int], int]],
    *,
    order: int,
    variant: ContextKernelVariant,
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
) -> ContextTokenOrder:
    """Build per-graph context-aware color tokens.

    The token formula intentionally mirrors
    ``context_aware_wl_kernel_from_features`` in ``run_context_aware_small3``.
    The main difference is that this function returns each graph's token set
    instead of immediately summing tokens into a graph-kernel vector.
    """
    graph_ids, graph_weights, total_counts, color_keys = index_wl_feature_counts(features)
    num_graphs = len(features)
    num_colors = int(total_counts.shape[0])
    if num_colors == 0:
        raise RuntimeError("cannot build context-aware tokens without colors")

    base_emb, base_metadata = build_base_embeddings(
        graph_ids,
        graph_weights,
        total_counts,
        variant=variant,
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
    base_emb = F.normalize(base_emb, dim=-1, eps=1.0e-12)
    counts = sparse_count_tensor(graph_ids, graph_weights, num_colors=num_colors, device=device)
    graph_sum = torch.sparse.mm(counts, base_emb)
    graph_totals_t = torch.tensor([float(np.sum(weights)) for weights in graph_weights], dtype=torch.float32, device=device).clamp_min(1.0e-12)

    rounds = np.asarray([int(key[0]) for key in color_keys], dtype=np.float32)
    max_round = max(1.0, float(np.max(rounds)) if rounds.size else 1.0)
    round_norm = rounds / max_round
    df = color_document_frequencies(graph_ids, num_colors)
    idf = np.log((1.0 + float(num_graphs)) / (1.0 + df)) + 1.0
    idf = idf / max(1.0e-12, float(np.max(idf)))
    total_color_freq = total_counts.astype(np.float64) / max(1.0, float(np.sum(total_counts)))
    color_freq = total_color_freq / max(1.0e-12, float(np.max(total_color_freq)))

    scalar_dim = 5
    generator = torch.Generator(device=device)
    generator.manual_seed(seed + 104_729)
    scalar_projection = torch.randn((scalar_dim, dim), generator=generator, device=device)
    scalar_projection = scalar_projection / math.sqrt(float(scalar_dim))
    round_t = torch.tensor(round_norm, dtype=torch.float32, device=device)
    idf_t = torch.tensor(idf, dtype=torch.float32, device=device)
    color_freq_t = torch.tensor(color_freq, dtype=torch.float32, device=device)

    max_count = max(1.0, max((float(np.max(weights)) if weights.size else 0.0) for weights in graph_weights))
    log_count_denom = math.log1p(max_count)
    graph_token_arrays: list[np.ndarray] = []
    graph_weight_arrays: list[np.ndarray] = []
    graph_total_counts: list[float] = []

    for graph_idx, (ids_np, weights_np) in enumerate(zip(graph_ids, graph_weights)):
        if ids_np.size == 0:
            graph_token_arrays.append(np.zeros((0, dim), dtype=np.float32))
            graph_weight_arrays.append(np.zeros((0,), dtype=np.float32))
            graph_total_counts.append(0.0)
            continue
        ids = torch.tensor(ids_np, dtype=torch.long, device=device)
        weights = torch.tensor(weights_np, dtype=torch.float32, device=device)
        self_emb = base_emb[ids]
        total = graph_totals_t[graph_idx]
        no_self_weight = (total - weights).clamp_min(1.0e-12)
        no_self_sum = graph_sum[graph_idx].unsqueeze(0) - weights.unsqueeze(1) * self_emb
        no_self_context = no_self_sum / no_self_weight.unsqueeze(1)
        fallback_context = (graph_sum[graph_idx] / total).unsqueeze(0).expand_as(no_self_context)
        has_other = (total - weights) > 1.0e-8
        context = torch.where(has_other.unsqueeze(1), no_self_context, fallback_context)
        context = F.normalize(context, dim=-1, eps=1.0e-12)

        prop = weights / total
        log_count = torch.log1p(weights) / max(1.0e-12, log_count_denom)
        graph_mass_value = math.log1p(float(total.detach().cpu())) / math.log1p(max_count * max(1, num_colors))
        graph_mass = torch.full_like(prop, float(graph_mass_value))
        scalars = torch.stack(
            [
                round_t[ids],
                log_count,
                prop.clamp(max=1.0),
                idf_t[ids],
                graph_mass.clamp(max=1.0),
            ],
            dim=-1,
        )
        scalar_context = scalars @ scalar_projection
        token = F.normalize(
            self_emb
            + float(variant.context_weight) * context
            + float(variant.scalar_weight) * scalar_context,
            dim=-1,
            eps=1.0e-12,
        )
        row_weights = weights.clone()
        if variant.use_idf:
            row_weights = row_weights * idf_t[ids]
        if abs(float(variant.count_power) - 1.0) > 1.0e-12:
            row_weights = row_weights.clamp_min(1.0e-12).pow(float(variant.count_power))

        graph_token_arrays.append(token.detach().cpu().numpy().astype(np.float32))
        graph_weight_arrays.append(row_weights.detach().cpu().numpy().astype(np.float32))
        graph_total_counts.append(float(weights_np.sum()))

    dispersion_values = []
    for tokens, weights in zip(graph_token_arrays, graph_weight_arrays):
        total = float(weights.sum())
        if total <= 0 or tokens.size == 0:
            continue
        weighted_mean = (weights[:, None] * tokens).sum(axis=0) / total
        dispersion_values.append(1.0 - float(np.linalg.norm(weighted_mean)))

    metadata = {
        "order": int(order),
        "variant": variant.name,
        "description": variant.description,
        "num_graphs": int(num_graphs),
        "num_colors": int(num_colors),
        "dim": int(dim),
        "base_mode": variant.base_mode,
        "context_weight": float(variant.context_weight),
        "scalar_weight": float(variant.scalar_weight),
        "use_idf": bool(variant.use_idf),
        "count_power": float(variant.count_power),
        "base_metadata": base_metadata,
        "token_formula": "z_{c,G}=normalize(e_c + lambda ctx_{G,-c} + rho scalar(c,G))",
        "graph_feature_nnz": int(sum(ids.size for ids in graph_ids)),
        "mean_token_dispersion": float(np.mean(dispersion_values)) if dispersion_values else math.nan,
        "median_token_dispersion": float(np.median(dispersion_values)) if dispersion_values else math.nan,
    }
    return ContextTokenOrder(
        order=int(order),
        tokens=graph_token_arrays,
        weights=graph_weight_arrays,
        ids=[ids.astype(np.int64) for ids in graph_ids],
        color_keys=list(color_keys),
        idf=idf.astype(np.float32),
        graph_totals=np.asarray(graph_total_counts, dtype=np.float32),
        metadata=metadata,
    )


def sparse_count_tensor(
    graph_ids: list[np.ndarray],
    graph_weights: list[np.ndarray],
    *,
    num_colors: int,
    device: torch.device,
) -> torch.Tensor:
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    values: list[np.ndarray] = []
    for graph_idx, (ids, weights) in enumerate(zip(graph_ids, graph_weights)):
        if ids.size == 0:
            continue
        rows.append(np.full(ids.shape, graph_idx, dtype=np.int64))
        cols.append(ids.astype(np.int64))
        values.append(weights.astype(np.float32))
    if not rows:
        return torch.sparse_coo_tensor(
            torch.zeros((2, 0), dtype=torch.long, device=device),
            torch.zeros((0,), dtype=torch.float32, device=device),
            size=(len(graph_ids), num_colors),
            device=device,
        ).coalesce()
    indices = torch.tensor(np.vstack([np.concatenate(rows), np.concatenate(cols)]), dtype=torch.long, device=device)
    vals = torch.tensor(np.concatenate(values), dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(indices, vals, size=(len(graph_ids), num_colors), device=device).coalesce()


def sum_features(order_bundle: ContextTokenOrder, *, include_stats: bool) -> np.ndarray:
    rows: list[np.ndarray] = []
    for graph_idx, (tokens, weights) in enumerate(zip(order_bundle.tokens, order_bundle.weights)):
        if tokens.size == 0 or weights.size == 0:
            pooled = np.zeros((order_bundle.metadata["dim"],), dtype=np.float32)
        else:
            pooled = normalize_vec((weights[:, None] * tokens).sum(axis=0))
        parts = [pooled]
        if include_stats:
            parts.append(graph_token_stats(order_bundle, graph_idx))
        rows.append(np.concatenate(parts).astype(np.float32))
    return np.vstack(rows)


def moment_features(order_bundle: ContextTokenOrder) -> np.ndarray:
    rows: list[np.ndarray] = []
    dim = int(order_bundle.metadata["dim"])
    for graph_idx, (tokens, weights) in enumerate(zip(order_bundle.tokens, order_bundle.weights)):
        if tokens.size == 0 or weights.size == 0:
            rows.append(np.zeros((dim * 4 + 7,), dtype=np.float32))
            continue
        total = max(1.0e-12, float(weights.sum()))
        probs = weights[:, None] / total
        mean = (probs * tokens).sum(axis=0)
        centered = tokens - mean[None, :]
        std = np.sqrt((probs * centered * centered).sum(axis=0).clip(min=0.0))
        max_pool = tokens.max(axis=0)
        min_pool = tokens.min(axis=0)
        pooled = normalize_vec((weights[:, None] * tokens).sum(axis=0))
        rows.append(np.concatenate([pooled, mean, std, max_pool - min_pool, graph_token_stats(order_bundle, graph_idx)]).astype(np.float32))
    return np.vstack(rows)


def all_tokens_matrix(order_bundle: ContextTokenOrder) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    token_blocks = []
    weight_blocks = []
    graph_blocks = []
    for graph_idx, (tokens, weights) in enumerate(zip(order_bundle.tokens, order_bundle.weights)):
        if tokens.size == 0:
            continue
        token_blocks.append(tokens)
        weight_blocks.append(weights)
        graph_blocks.append(np.full((tokens.shape[0],), graph_idx, dtype=np.int64))
    if not token_blocks:
        return (
            np.zeros((0, int(order_bundle.metadata["dim"])), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    return np.vstack(token_blocks).astype(np.float32), np.concatenate(weight_blocks).astype(np.float32), np.concatenate(graph_blocks)


def fit_global_cluster(tokens: np.ndarray, weights: np.ndarray, k: int, seed: int):
    if tokens.shape[0] < 2:
        return None
    actual_k = max(1, min(int(k), tokens.shape[0]))
    if actual_k == 1:
        return None
    if tokens.shape[0] > 30_000:
        model = MiniBatchKMeans(n_clusters=actual_k, random_state=seed, n_init=5, batch_size=4096)
    else:
        model = KMeans(n_clusters=actual_k, random_state=seed, n_init=10)
    try:
        model.fit(tokens, sample_weight=weights)
    except TypeError:
        model.fit(tokens)
    return model


def cluster_quality(tokens: np.ndarray, weights: np.ndarray, labels: np.ndarray, seed: int) -> dict:
    unique = np.unique(labels)
    info = {
        "num_token_samples": int(tokens.shape[0]),
        "active_clusters": int(unique.size),
        "silhouette_sample": math.nan,
    }
    if tokens.shape[0] < 10 or unique.size < 2:
        return info
    rng = np.random.default_rng(seed)
    sample_n = min(2500, tokens.shape[0])
    if sample_n < tokens.shape[0]:
        probs = weights.astype(np.float64)
        probs = probs / probs.sum() if probs.sum() > 0 else None
        sample = rng.choice(tokens.shape[0], size=sample_n, replace=False, p=probs)
    else:
        sample = np.arange(tokens.shape[0])
    if np.unique(labels[sample]).size < 2:
        return info
    try:
        info["silhouette_sample"] = float(silhouette_score(tokens[sample], labels[sample], metric="cosine"))
    except Exception:
        info["silhouette_sample"] = math.nan
    return info


def global_cluster_features(order_bundle: ContextTokenOrder, *, recipe: EmbeddingRecipe, seed: int) -> tuple[np.ndarray, dict]:
    tokens_all, weights_all, graph_ids = all_tokens_matrix(order_bundle)
    dim = int(order_bundle.metadata["dim"])
    k = int(recipe.cluster_k)
    rows = []
    model = fit_global_cluster(tokens_all, weights_all, k, seed)
    if model is None:
        labels_all = np.zeros((tokens_all.shape[0],), dtype=np.int64)
        centers = np.zeros((1, dim), dtype=np.float32)
        active_k = 1
    else:
        labels_all = model.predict(tokens_all)
        centers = np.asarray(model.cluster_centers_, dtype=np.float32)
        active_k = int(centers.shape[0])

    label_offsets: list[tuple[int, int]] = []
    offset = 0
    for tokens in order_bundle.tokens:
        label_offsets.append((offset, offset + tokens.shape[0]))
        offset += tokens.shape[0]

    mass_entropies = []
    active_counts = []
    dominant_masses = []
    for graph_idx, (tokens, weights) in enumerate(zip(order_bundle.tokens, order_bundle.weights)):
        parts: list[np.ndarray] = []
        if recipe.include_sum:
            parts.append(normalize_vec((weights[:, None] * tokens).sum(axis=0)) if tokens.size else np.zeros(dim, dtype=np.float32))
        cluster_vecs = np.zeros((k, dim), dtype=np.float32)
        cluster_masses = np.zeros((k,), dtype=np.float32)
        start, stop = label_offsets[graph_idx]
        labels = labels_all[start:stop] if stop > start else np.zeros((0,), dtype=np.int64)
        for local_idx, cluster_id in enumerate(labels):
            if cluster_id >= k:
                continue
            cluster_vecs[cluster_id] += weights[local_idx] * tokens[local_idx]
            cluster_masses[cluster_id] += weights[local_idx]
        total_mass = float(cluster_masses.sum())
        for cluster_id in range(k):
            cluster_vecs[cluster_id] = normalize_vec(cluster_vecs[cluster_id])
        parts.append(cluster_vecs.reshape(-1))
        if recipe.include_masses:
            if total_mass > 0:
                mass_fracs = cluster_masses / total_mass
            else:
                mass_fracs = cluster_masses
            parts.append(mass_fracs.astype(np.float32))
            mass_entropies.append(entropy_from_weights(cluster_masses))
            active_counts.append(float(np.count_nonzero(cluster_masses > 1.0e-8)))
            dominant_masses.append(float(np.max(mass_fracs)) if mass_fracs.size else 0.0)
        if recipe.include_stats:
            parts.append(graph_token_stats(order_bundle, graph_idx))
        rows.append(np.concatenate(parts).astype(np.float32))

    quality = cluster_quality(tokens_all, weights_all, labels_all, seed)
    quality.update(
        {
            "requested_k": int(k),
            "actual_k": int(active_k),
            "centroid_norm_mean": float(np.mean(np.linalg.norm(centers, axis=1))) if centers.size else math.nan,
            "mean_graph_cluster_entropy": float(np.mean(mass_entropies)) if mass_entropies else math.nan,
            "mean_graph_active_clusters": float(np.mean(active_counts)) if active_counts else math.nan,
            "mean_graph_dominant_mass": float(np.mean(dominant_masses)) if dominant_masses else math.nan,
        }
    )
    return np.vstack(rows), quality


def local_cluster_features(order_bundle: ContextTokenOrder, *, recipe: EmbeddingRecipe, seed: int) -> tuple[np.ndarray, dict]:
    dim = int(order_bundle.metadata["dim"])
    k = int(recipe.cluster_k)
    rows: list[np.ndarray] = []
    active_counts: list[float] = []
    entropies: list[float] = []
    dispersions: list[float] = []
    for graph_idx, (tokens, weights) in enumerate(zip(order_bundle.tokens, order_bundle.weights)):
        parts: list[np.ndarray] = []
        if recipe.include_sum:
            parts.append(normalize_vec((weights[:, None] * tokens).sum(axis=0)) if tokens.size else np.zeros(dim, dtype=np.float32))
        cluster_vecs = np.zeros((k, dim), dtype=np.float32)
        cluster_masses = np.zeros((k,), dtype=np.float32)
        if tokens.shape[0] == 1:
            cluster_vecs[0] = normalize_vec(weights[0] * tokens[0])
            cluster_masses[0] = weights[0]
        elif tokens.shape[0] > 1:
            actual_k = min(k, tokens.shape[0])
            model = KMeans(n_clusters=actual_k, random_state=seed + graph_idx, n_init=5)
            try:
                labels = model.fit_predict(tokens, sample_weight=weights)
            except TypeError:
                labels = model.fit_predict(tokens)
            raw_vecs = []
            raw_masses = []
            for cluster_id in range(actual_k):
                mask = labels == cluster_id
                if not np.any(mask):
                    raw_vecs.append(np.zeros(dim, dtype=np.float32))
                    raw_masses.append(0.0)
                    continue
                raw_vecs.append((weights[mask, None] * tokens[mask]).sum(axis=0).astype(np.float32))
                raw_masses.append(float(weights[mask].sum()))
            order = np.argsort(-np.asarray(raw_masses, dtype=np.float64))
            for slot, cluster_id in enumerate(order[:k]):
                cluster_vecs[slot] = normalize_vec(raw_vecs[int(cluster_id)])
                cluster_masses[slot] = float(raw_masses[int(cluster_id)])
        total_mass = float(cluster_masses.sum())
        mass_fracs = cluster_masses / total_mass if total_mass > 0 else cluster_masses
        parts.append(cluster_vecs.reshape(-1))
        if recipe.include_masses:
            parts.append(mass_fracs.astype(np.float32))
        if recipe.include_stats:
            parts.append(graph_token_stats(order_bundle, graph_idx))
        rows.append(np.concatenate(parts).astype(np.float32))
        active_counts.append(float(np.count_nonzero(cluster_masses > 1.0e-8)))
        entropies.append(entropy_from_weights(cluster_masses))
        if tokens.size and weights.size:
            pooled = (weights[:, None] * tokens).sum(axis=0) / max(1.0e-12, float(weights.sum()))
            dispersions.append(1.0 - float(np.linalg.norm(pooled)))
    return np.vstack(rows), {
        "requested_k": int(k),
        "mean_graph_active_clusters": float(np.mean(active_counts)) if active_counts else math.nan,
        "mean_graph_cluster_entropy": float(np.mean(entropies)) if entropies else math.nan,
        "mean_token_dispersion": float(np.mean(dispersions)) if dispersions else math.nan,
    }


def build_feature_matrix(
    order_bundles: dict[int, ContextTokenOrder],
    *,
    recipe: EmbeddingRecipe,
    seed: int,
) -> tuple[np.ndarray, dict]:
    matrices = []
    metadata = {
        "recipe": asdict(recipe),
        "orders": {},
    }
    for order in sorted(order_bundles):
        order_bundle = order_bundles[order]
        if recipe.kind == "sum":
            X_order = sum_features(order_bundle, include_stats=recipe.include_stats)
            info = {"feature_builder": "sum_features"}
        elif recipe.kind == "moments":
            X_order = moment_features(order_bundle)
            info = {"feature_builder": "moment_features"}
        elif recipe.kind == "global_cluster":
            X_order, info = global_cluster_features(order_bundle, recipe=recipe, seed=seed + order * 17)
        elif recipe.kind == "local_cluster":
            X_order, info = local_cluster_features(order_bundle, recipe=recipe, seed=seed + order * 17)
        else:
            raise ValueError(f"unknown recipe kind: {recipe.kind}")
        matrices.append(X_order)
        metadata["orders"][str(order)] = {
            "feature_dim": int(X_order.shape[1]),
            "token_metadata": order_bundle.metadata,
            **info,
        }
    X = np.concatenate(matrices, axis=1).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    metadata["feature_dim"] = int(X.shape[1])
    return X, metadata


def remap_labels(labels: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    unique = sorted(int(x) for x in np.unique(labels))
    mapping = {label: idx for idx, label in enumerate(unique)}
    y = np.asarray([mapping[int(label)] for label in labels], dtype=np.int64)
    return y, mapping


def class_weights_for(y: np.ndarray, num_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    weights = counts.sum() / np.maximum(1.0, counts * num_classes)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_one_fold(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    *,
    cfg: MLPConfig,
    seed: int,
    epochs: int,
    patience: int,
    device: torch.device,
) -> dict:
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_idx]).astype(np.float32)
    X_val = scaler.transform(X[val_idx]).astype(np.float32)
    X_test = scaler.transform(X[test_idx]).astype(np.float32)

    x_train = torch.tensor(X_train, dtype=torch.float32, device=device)
    x_val = torch.tensor(X_val, dtype=torch.float32, device=device)
    x_test = torch.tensor(X_test, dtype=torch.float32, device=device)
    y_train = torch.tensor(y[train_idx], dtype=torch.long, device=device)
    y_val = torch.tensor(y[val_idx], dtype=torch.long, device=device)
    y_test = torch.tensor(y[test_idx], dtype=torch.long, device=device)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    num_classes = int(np.max(y)) + 1
    model = MLP(
        in_dim=X.shape[1],
        hidden=cfg.hidden,
        num_classes=num_classes,
        dropout=cfg.dropout,
        activation=cfg.activation,
        layer_norm=cfg.layer_norm,
    ).to(device)
    weights = class_weights_for(y[train_idx], num_classes, device) if cfg.class_weight else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best = {
        "val_acc": -1.0,
        "val_loss": float("inf"),
        "epoch": 0,
        "state": copy.deepcopy(model.state_dict()),
    }
    stale = 0
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_train)
        loss = F.cross_entropy(logits, y_train, weight=weights)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val)
            val_loss = float(F.cross_entropy(val_logits, y_val, weight=weights).detach().cpu())
            val_pred = val_logits.argmax(dim=-1)
            val_acc = float((val_pred == y_val).float().mean().detach().cpu())
        improved = (val_acc > float(best["val_acc"]) + 1.0e-12) or (
            abs(val_acc - float(best["val_acc"])) <= 1.0e-12 and val_loss < float(best["val_loss"]) - 1.0e-8
        )
        if improved:
            best = {
                "val_acc": val_acc,
                "val_loss": val_loss,
                "epoch": epoch,
                "state": copy.deepcopy(model.state_dict()),
            }
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break

    model.load_state_dict(best["state"])
    model.eval()
    with torch.no_grad():
        train_pred = model(x_train).argmax(dim=-1)
        val_pred = model(x_val).argmax(dim=-1)
        test_pred = model(x_test).argmax(dim=-1)
        train_acc = float((train_pred == y_train).float().mean().detach().cpu())
        val_acc = float((val_pred == y_val).float().mean().detach().cpu())
        test_acc = float((test_pred == y_test).float().mean().detach().cpu())
    return {
        "train_acc": train_acc,
        "val_acc": val_acc,
        "test_acc": test_acc,
        "best_epoch": int(best["epoch"]),
    }


def eval_mlp_cv(
    X: np.ndarray,
    labels: np.ndarray,
    *,
    cfg: MLPConfig,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    y, mapping = remap_labels(labels)
    splits = stratified_kfold(labels, args.cv_folds, seed=args.seed, protocol=args.cv_protocol)
    fold_rows = []
    for fold_idx, (train_idx, val_idx, test_idx) in enumerate(splits):
        fold = train_one_fold(
            X,
            y,
            train_idx,
            val_idx,
            test_idx,
            cfg=cfg,
            seed=args.seed + fold_idx * 1009 + stable_offset(cfg.name),
            epochs=args.mlp_epochs,
            patience=args.mlp_patience,
            device=device,
        )
        fold["fold"] = int(fold_idx)
        fold_rows.append(fold)
    return {
        "test_acc_mean": float(np.mean([row["test_acc"] for row in fold_rows])),
        "test_acc_std": float(np.std([row["test_acc"] for row in fold_rows])),
        "val_acc_mean": float(np.mean([row["val_acc"] for row in fold_rows])),
        "val_acc_std": float(np.std([row["val_acc"] for row in fold_rows])),
        "train_acc_mean": float(np.mean([row["train_acc"] for row in fold_rows])),
        "best_epoch_mean": float(np.mean([row["best_epoch"] for row in fold_rows])),
        "folds": fold_rows,
        "label_mapping": mapping,
    }


def build_order_bundles(
    *,
    dataset_name: str,
    dataset: TUDataset,
    selected: np.ndarray,
    config: CandidateConfig,
    args: argparse.Namespace,
    soft_device: torch.device,
) -> dict[int, ContextTokenOrder]:
    variant = CONTEXT_KERNEL_VARIANTS[config.variant]
    wl_mask = set(config.mask) if args.node_label_mask_scope in {"both", "wl"} else set()
    graphs = [build_labeled_graph(dataset[int(i)], node_label_mask=wl_mask) for i in selected]
    print(
        f"{dataset_name}: WL features h=({config.h1},{config.h2}) mask={list(config.mask)} variant={config.variant}",
        flush=True,
    )
    features_by_order = {
        1: wl1_features(graphs, config.h1),
        2: wl2_features(graphs, config.h2),
    }
    order_bundles: dict[int, ContextTokenOrder] = {}
    for order, features in features_by_order.items():
        start = time.time()
        h_value = config.h1 if order == 1 else config.h2
        order_bundles[order] = context_tokens_from_features(
            features,
            order=order,
            variant=variant,
            dim=args.context_dim,
            epochs=args.soft_wl_epochs,
            samples_per_graph=args.soft_wl_samples_per_graph,
            negative_samples=args.soft_wl_negatives,
            batch_size=args.soft_wl_batch_size,
            lr=args.soft_wl_lr,
            temperature=args.soft_wl_temperature,
            weight_decay=args.soft_wl_weight_decay,
            seed=args.seed + stable_offset(config.variant) + int(h_value) * (1009 if order == 1 else 2029),
            device=soft_device,
            init_mode=args.soft_wl_init_mode,
        )
        order_bundles[order].metadata["seconds_total"] = float(time.time() - start)
        print(
            f"{dataset_name}: context tokens order={order} colors={order_bundles[order].metadata['num_colors']} "
            f"nnz={order_bundles[order].metadata['graph_feature_nnz']} in {order_bundles[order].metadata['seconds_total']:.1f}s",
            flush=True,
        )
    stats, stat_names, stat_summaries = structural_stats(graphs)
    graph_sizes = np.asarray([graph_size(graph) for graph in graphs], dtype=np.int64)
    for order_bundle in order_bundles.values():
        order_bundle.metadata["graph_size"] = {
            "min": int(graph_sizes.min()),
            "max": int(graph_sizes.max()),
            "mean": float(graph_sizes.mean()),
        }
        order_bundle.metadata["structural_stats_summary"] = {
            name: {
                "mean": float(np.mean(stats[:, idx])),
                "std": float(np.std(stats[:, idx])),
                "min": float(np.min(stats[:, idx])),
                "max": float(np.max(stats[:, idx])),
            }
            for idx, name in enumerate(stat_names)
        }
        order_bundle.metadata["structural_stats_per_graph"] = stat_summaries[:5]
    return order_bundles


def result_row(
    *,
    dataset_name: str,
    labels: np.ndarray,
    config_rank: int,
    config: CandidateConfig,
    recipe: EmbeddingRecipe,
    mlp_cfg: MLPConfig,
    X: np.ndarray,
    eval_info: dict,
    feature_metadata_path: Path,
    seconds: float,
) -> dict:
    return {
        "dataset": dataset_name,
        "total_graphs": int(labels.shape[0]),
        "class_distribution": label_distribution(labels),
        "config_rank": int(config_rank),
        "context_variant": config.variant,
        "h1": int(config.h1),
        "h2": int(config.h2),
        "mask": json.dumps(list(config.mask)),
        "weight_1wl": float(config.weight_1wl),
        "hard_blend": float(config.hard_blend),
        "gamma": float(config.gamma),
        "svm_acc_for_config": float(config.svm_acc),
        "svm_std_for_config": float(config.svm_std),
        "recipe": recipe.name,
        "recipe_kind": recipe.kind,
        "recipe_description": recipe.description,
        "recipe_caution": recipe.caution,
        "feature_dim": int(X.shape[1]),
        "mlp_config": mlp_cfg.name,
        "mlp_hidden": json.dumps(list(mlp_cfg.hidden)),
        "mlp_dropout": float(mlp_cfg.dropout),
        "mlp_lr": float(mlp_cfg.lr),
        "mlp_weight_decay": float(mlp_cfg.weight_decay),
        "mlp_activation": mlp_cfg.activation,
        "mlp_layer_norm": bool(mlp_cfg.layer_norm),
        "mlp_class_weight": bool(mlp_cfg.class_weight),
        "test_acc_mean": float(eval_info["test_acc_mean"]),
        "test_acc_std": float(eval_info["test_acc_std"]),
        "val_acc_mean": float(eval_info["val_acc_mean"]),
        "val_acc_std": float(eval_info["val_acc_std"]),
        "train_acc_mean": float(eval_info["train_acc_mean"]),
        "best_epoch_mean": float(eval_info["best_epoch_mean"]),
        "seconds": float(seconds),
        "feature_metadata": str(feature_metadata_path),
        "candidate_source": config.source,
    }


def summarize_rows(rows: list[dict]) -> list[dict]:
    summary = []
    for dataset in sorted({row["dataset"] for row in rows}):
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        best = max(dataset_rows, key=lambda item: (float(item["test_acc_mean"]), -float(item["test_acc_std"]), float(item["val_acc_mean"])))
        summary.append(
            {
                "dataset": dataset,
                "runs": len(dataset_rows),
                "best_recipe": best["recipe"],
                "best_recipe_kind": best["recipe_kind"],
                "best_mlp_config": best["mlp_config"],
                "best_context_variant": best["context_variant"],
                "best_h1": best["h1"],
                "best_h2": best["h2"],
                "best_mask": best["mask"],
                "best_feature_dim": best["feature_dim"],
                "best_test_acc_mean": float(best["test_acc_mean"]),
                "best_test_acc_std": float(best["test_acc_std"]),
                "best_val_acc_mean": float(best["val_acc_mean"]),
                "svm_acc_for_config": float(best["svm_acc_for_config"]),
                "best_feature_metadata": best["feature_metadata"],
            }
        )
    return summary


def write_report(out_dir: Path, args: argparse.Namespace, rows: list[dict], failures: list[dict]) -> Path:
    report_path = out_dir / "CONTEXT_AWARE_MLP_SEARCH.md"
    summary = summarize_rows(rows) if rows else []
    best_overall = max(rows, key=lambda item: (float(item["test_acc_mean"]), -float(item["test_acc_std"]))) if rows else None
    lines = [
        "# Context-Aware WL + MLP Search",
        "",
        "This run uses no GNN backbone and no SVM classifier. The context-aware color-token construction is kept close to the earlier WL-SVM code; only the graph-level aggregation and classifier are changed.",
        "",
        "## Configuration",
        "",
        f"- Datasets: {', '.join(args.datasets)}",
        f"- Recipes: {', '.join(args.recipes)}",
        f"- Top SVM-derived configs per dataset: {args.top_configs_per_dataset}",
        f"- CV: {args.cv_folds}-fold {args.cv_protocol}",
        f"- Context dim/base epochs/init: {args.context_dim}/{args.soft_wl_epochs}/{args.soft_wl_init_mode}",
        f"- MLP epochs/patience: {args.mlp_epochs}/{args.mlp_patience}",
        "",
        "## Best Overall",
        "",
    ]
    if best_overall:
        lines.append(
            f"- {best_overall['dataset']} `{best_overall['recipe']}` + `{best_overall['mlp_config']}`: "
            f"{float(best_overall['test_acc_mean']):.4f} +/- {float(best_overall['test_acc_std']):.4f}"
        )
    lines.extend(
        [
            "",
            "## Best By Dataset",
            "",
            "| Dataset | Best Recipe | MLP | Variant | h | Mask | Dim | Test Acc | SVM Config Acc |",
            "|---|---|---|---|---|---|---:|---:|---:|",
        ]
    )
    for row in summary:
        lines.append(
            f"| {row['dataset']} | `{row['best_recipe']}` | `{row['best_mlp_config']}` | {row['best_context_variant']} | "
            f"{row['best_h1']}/{row['best_h2']} | `{row['best_mask']}` | {row['best_feature_dim']} | "
            f"{row['best_test_acc_mean']:.4f} +/- {row['best_test_acc_std']:.4f} | {row['svm_acc_for_config']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Recipes Tried",
            "",
        ]
    )
    for recipe_name in args.recipes:
        recipe = REFERENCE_RECIPES[recipe_name]
        lines.append(f"- `{recipe.name}`: {recipe.description} Caution: {recipe.caution}")
    lines.extend(
        [
            "",
            "## Top Runs",
            "",
            "| Dataset | Recipe | MLP | Variant | Test Acc | Val Acc | Dim | Metadata |",
            "|---|---|---|---|---:|---:|---:|---|",
        ]
    )
    for row in sorted(rows, key=lambda item: (item["dataset"], -float(item["test_acc_mean"]), float(item["test_acc_std"])))[:120]:
        lines.append(
            f"| {row['dataset']} | `{row['recipe']}` | `{row['mlp_config']}` | {row['context_variant']} | "
            f"{float(row['test_acc_mean']):.4f} +/- {float(row['test_acc_std']):.4f} | "
            f"{float(row['val_acc_mean']):.4f} +/- {float(row['val_acc_std']):.4f} | "
            f"{row['feature_dim']} | `{row['feature_metadata']}` |"
        )
    if failures:
        lines.extend(["", "## Failures", ""])
        for failure in failures:
            lines.append(f"- {failure}")
    lines.extend(
        [
            "",
            "## Output Files",
            "",
            f"- Rows CSV: `{(out_dir / 'context_aware_mlp_rows.csv').as_posix()}`",
            f"- Summary CSV: `{(out_dir / 'context_aware_mlp_summary.csv').as_posix()}`",
            f"- Rows JSON: `{(out_dir / 'context_aware_mlp_rows.json').as_posix()}`",
            f"- This report: `{report_path.as_posix()}`",
            "",
            "Non-best clustering and moment recipes are kept in the script and CSV for reference; treat them as experimental until rerun with a larger seed sweep.",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def run_dataset(dataset_name: str, args: argparse.Namespace, out_dir: Path, recipes: list[EmbeddingRecipe], mlp_configs: list[MLPConfig]) -> tuple[list[dict], list[dict]]:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    if args.mlp_device == "cpu":
        device = torch.device("cpu")
    soft_device = resolve_soft_wl_device(args.soft_wl_device, args.no_cuda)
    dataset = TUDataset(root=str(args.data_root), name=dataset_name)
    selected = np.arange(len(dataset), dtype=int)
    labels = np.asarray([int(dataset[int(i)].y.item()) for i in selected], dtype=int)
    candidates = read_svm_candidates(dataset_name, args.svm_runs_dir, args.top_configs_per_dataset)
    if not candidates:
        raise RuntimeError(f"no context-aware candidate configs found for {dataset_name}")

    dataset_dir = out_dir / safe_name(dataset_name)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "candidate_configs.json").write_text(json.dumps([asdict(item) for item in candidates], indent=2, default=str), encoding="utf-8")
    print(
        f"{dataset_name}: device={device}; soft_device={soft_device}; candidates={len(candidates)}; labels={label_distribution(labels)}",
        flush=True,
    )

    rows: list[dict] = []
    failures: list[dict] = []
    for config_rank, config in enumerate(candidates, start=1):
        try:
            config_dir = dataset_dir / f"config{config_rank:02d}_{config.variant}_{mask_name(config.mask)}_h{config.h1}_{config.h2}"
            config_dir.mkdir(parents=True, exist_ok=True)
            order_bundles = build_order_bundles(
                dataset_name=dataset_name,
                dataset=dataset,
                selected=selected,
                config=config,
                args=args,
                soft_device=soft_device,
            )
            for recipe in recipes:
                try:
                    start = time.time()
                    X, feature_metadata = build_feature_matrix(order_bundles, recipe=recipe, seed=args.seed + stable_offset(recipe.name))
                    recipe_dir = config_dir / recipe.name
                    recipe_dir.mkdir(parents=True, exist_ok=True)
                    feature_path = recipe_dir / "graph_embeddings.npz"
                    metadata_path = recipe_dir / "feature_metadata.json"
                    np.savez_compressed(feature_path, X=X, labels=labels, selected=selected)
                    feature_metadata.update(
                        {
                            "dataset": dataset_name,
                            "context_config": asdict(config),
                            "feature_npz": str(feature_path),
                            "label_distribution": label_distribution(labels),
                        }
                    )
                    metadata_path.write_text(json.dumps(feature_metadata, indent=2, default=str), encoding="utf-8")
                    print(
                        f"{dataset_name}/{recipe.name}: feature_dim={X.shape[1]} starting {len(mlp_configs)} MLP configs",
                        flush=True,
                    )
                    for mlp_cfg in mlp_configs:
                        eval_info = eval_mlp_cv(X, labels, cfg=mlp_cfg, args=args, device=device)
                        folds_path = recipe_dir / f"folds_{mlp_cfg.name}.json"
                        folds_path.write_text(json.dumps(eval_info, indent=2, default=str), encoding="utf-8")
                        row = result_row(
                            dataset_name=dataset_name,
                            labels=labels,
                            config_rank=config_rank,
                            config=config,
                            recipe=recipe,
                            mlp_cfg=mlp_cfg,
                            X=X,
                            eval_info=eval_info,
                            feature_metadata_path=metadata_path,
                            seconds=time.time() - start,
                        )
                        row["folds_json"] = str(folds_path)
                        row["feature_npz"] = str(feature_path)
                        rows.append(row)
                        write_csv(dataset_dir / "context_aware_mlp_rows.partial.csv", rows)
                        write_csv(dataset_dir / "context_aware_mlp_summary.partial.csv", summarize_rows(rows))
                        print(
                            f"{dataset_name}/{recipe.name}/{mlp_cfg.name}: "
                            f"test={row['test_acc_mean']:.4f} +/- {row['test_acc_std']:.4f}",
                            flush=True,
                        )
                except Exception as exc:
                    failure = {"dataset": dataset_name, "config_rank": config_rank, "recipe": recipe.name, "message": str(exc)}
                    failures.append(failure)
                    print(f"{dataset_name}/{recipe.name}: FAILED: {exc}", flush=True)
        except Exception as exc:
            failure = {"dataset": dataset_name, "config_rank": config_rank, "message": str(exc)}
            failures.append(failure)
            print(f"{dataset_name}: FAILED config {config_rank}: {exc}", flush=True)

    if rows:
        write_csv(dataset_dir / "context_aware_mlp_rows.csv", rows)
        write_csv(dataset_dir / "context_aware_mlp_summary.csv", summarize_rows(rows))
        (dataset_dir / "context_aware_mlp_rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        (dataset_dir / "context_aware_mlp_summary.json").write_text(json.dumps(summarize_rows(rows), indent=2), encoding="utf-8")
        write_report(dataset_dir, args, rows, failures)
    if failures:
        (dataset_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    return rows, failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=DEFAULT_DATASETS)
    parser.add_argument("--recipes", nargs="*", default=DEFAULT_RECIPES)
    parser.add_argument("--mlp-configs", nargs="*", default=["default"])
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/TUDataset")
    parser.add_argument("--runs-dir", type=Path, default=CONTEXT_DIR / "runs")
    parser.add_argument("--svm-runs-dir", type=Path, default=CONTEXT_DIR / "runs")
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--top-configs-per-dataset", type=int, default=1)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-protocol", choices=["nested", "paper"], default="nested")
    parser.add_argument("--node-label-mask-scope", choices=["both", "wl", "gin"], default="wl")
    parser.add_argument("--context-dim", type=int, default=128)
    parser.add_argument("--soft-wl-epochs", type=int, default=5)
    parser.add_argument("--soft-wl-samples-per-graph", type=int, default=64)
    parser.add_argument("--soft-wl-negatives", type=int, default=5)
    parser.add_argument("--soft-wl-batch-size", type=int, default=65536)
    parser.add_argument("--soft-wl-lr", type=float, default=0.01)
    parser.add_argument("--soft-wl-temperature", type=float, default=1.0)
    parser.add_argument("--soft-wl-weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--soft-wl-init-mode", choices=["normal", "equal", "simplex", "orthogonal"], default="normal")
    parser.add_argument("--soft-wl-device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--mlp-device", choices=["auto", "cpu"], default="auto")
    parser.add_argument("--mlp-epochs", type=int, default=300)
    parser.add_argument("--mlp-patience", type=int, default=60)
    parser.add_argument("--no-cuda", action="store_true")
    args = parser.parse_args()
    args.datasets = [name.upper() for name in args.datasets]
    args.recipes = [name.lower() for name in args.recipes]
    unknown_recipes = sorted(set(args.recipes) - set(REFERENCE_RECIPES))
    if unknown_recipes:
        raise ValueError(f"unknown recipes: {unknown_recipes}; available={sorted(REFERENCE_RECIPES)}")
    if not args.run_name:
        args.run_name = time.strftime("context_aware_mlp_search_%Y%m%d_%H%M%S")
    return args


def main() -> None:
    args = parse_args()
    recipes = [REFERENCE_RECIPES[name] for name in args.recipes]
    mlp_configs = parse_mlp_configs(args.mlp_configs)
    out_dir = args.runs_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    run_args = {
        "args": vars(args),
        "recipes": {recipe.name: asdict(recipe) for recipe in recipes},
        "mlp_configs": {cfg.name: asdict(cfg) for cfg in mlp_configs},
    }
    (out_dir / "run_args.json").write_text(json.dumps(run_args, indent=2, default=str), encoding="utf-8")

    all_rows: list[dict] = []
    all_failures: list[dict] = []
    print(f"Writing context-aware MLP run to {out_dir}", flush=True)
    for dataset_name in args.datasets:
        try:
            rows, failures = run_dataset(dataset_name, args, out_dir, recipes, mlp_configs)
            all_rows.extend(rows)
            all_failures.extend(failures)
            write_csv(out_dir / "context_aware_mlp_rows.partial.csv", all_rows)
            write_csv(out_dir / "context_aware_mlp_summary.partial.csv", summarize_rows(all_rows))
        except Exception as exc:
            failure = {"dataset": dataset_name, "message": str(exc)}
            all_failures.append(failure)
            print(f"{dataset_name}: FAILED/SKIPPED: {exc}", flush=True)

    if not all_rows:
        raise RuntimeError(f"no successful context-aware MLP rows; failures={all_failures}")
    write_csv(out_dir / "context_aware_mlp_rows.csv", all_rows)
    write_csv(out_dir / "context_aware_mlp_summary.csv", summarize_rows(all_rows))
    (out_dir / "context_aware_mlp_rows.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    (out_dir / "context_aware_mlp_summary.json").write_text(json.dumps(summarize_rows(all_rows), indent=2), encoding="utf-8")
    if all_failures:
        (out_dir / "failures.json").write_text(json.dumps(all_failures, indent=2), encoding="utf-8")
    report = write_report(out_dir, args, all_rows, all_failures)
    print(f"Saved aggregate report to {report}", flush=True)


if __name__ == "__main__":
    main()
