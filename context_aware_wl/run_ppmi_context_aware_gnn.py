#!/usr/bin/env python3
"""Replace same-graph co-occurrence attraction with PPMI-weighted attraction.

This isolated runner keeps the selected context-aware GNN, graph kernels,
negative sampling, and optimization settings unchanged.  For a historical
``cooccur`` color base, it changes only which positive color pairs are pulled
together.

The event space matches the historical sampler: choose an eligible graph with
equal mass, draw two colors according to their graph-local count proportions,
and condition on the colors being distinct.  If ``q_g(i)`` is the normalized
count of color ``i`` in graph ``g`` and ``Z_g = 1 - sum_i q_g(i)^2``, then

    C(i,j) = sum_g q_g(i) q_g(j) / Z_g,  i != j
    PPMI(i,j) = max(log2(C(i,j) G / (C(i) C(j))), 0).

Each epoch first draws the same number of raw co-occurrence pairs as the old
trainer, then resamples that pool with probability proportional to PPMI.  This
keeps the number of positive updates fixed while removing attraction from
non-positive-PMI pairs.  The historical unigram^0.75 negative sampler remains
unchanged and supplies anti-collapse pressure.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csc_matrix, csr_matrix, triu


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
CONTEXT_DIR = ROOT / "context_aware_wl"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(CONTEXT_DIR))

import run_context_aware_gnn_search as historical_runner  # noqa: E402
import run_context_aware_small3 as historical_context  # noqa: E402
from train_gin_gine_wl_node_labels import (  # noqa: E402
    initialize_soft_wl_embeddings,
    sample_soft_wl_pairs,
    soft_wl_dot_product_stats,
)


@dataclass(frozen=True)
class PPMIStatistics:
    """Sparse sufficient statistics for exact pairwise PPMI lookup."""

    scaled_graph_probabilities: csc_matrix
    marginals: np.ndarray
    total_event_mass: float
    eligible_graphs: int
    graph_feature_nnz: int


@dataclass(frozen=True)
class ExhaustivePPMIPairs:
    """Memory-mapped table of every distinct pair with positive PPMI."""

    left: np.ndarray
    right: np.ndarray
    joint: np.ndarray
    ppmi: np.ndarray
    metadata: dict
    cache_path: Path


def build_ppmi_statistics(
    graph_ids: list[np.ndarray],
    graph_weights: list[np.ndarray],
    *,
    num_colors: int,
) -> PPMIStatistics:
    """Build graph-balanced statistics matching distinct-pair sampling.

    Each retained row stores ``q_g / sqrt(Z_g)``.  A column dot product then
    gives the exact conditional joint mass ``C(i,j)`` without materializing a
    potentially enormous color-by-color co-occurrence matrix.
    """
    if len(graph_ids) != len(graph_weights):
        raise ValueError("graph_ids and graph_weights must have equal length")
    if num_colors <= 0:
        raise ValueError("num_colors must be positive")

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    values: list[np.ndarray] = []
    marginals = np.zeros(num_colors, dtype=np.float64)
    eligible_graphs = 0

    for ids, weights in zip(graph_ids, graph_weights):
        ids = np.asarray(ids, dtype=np.int64)
        weights = np.asarray(weights, dtype=np.float64)
        if ids.ndim != 1 or weights.ndim != 1 or ids.size != weights.size:
            raise ValueError("each graph must provide aligned 1-D color IDs and weights")
        if ids.size < 2:
            continue
        if np.any(ids < 0) or np.any(ids >= num_colors):
            raise ValueError("graph color ID is outside [0, num_colors)")
        if np.any(weights < 0) or not np.all(np.isfinite(weights)):
            raise ValueError("graph color weights must be finite and non-negative")
        weight_sum = float(weights.sum())
        if weight_sum <= 0:
            continue
        probabilities = weights / weight_sum
        distinct_mass = float(1.0 - np.dot(probabilities, probabilities))
        if distinct_mass <= 1.0e-15:
            continue

        row = eligible_graphs
        eligible_graphs += 1
        rows.append(np.full(ids.size, row, dtype=np.int64))
        cols.append(ids)
        values.append(probabilities / math.sqrt(distinct_mass))
        marginals[ids] += probabilities * (1.0 - probabilities) / distinct_mass

    if eligible_graphs == 0:
        matrix = csc_matrix((0, num_colors), dtype=np.float64)
        nnz = 0
    else:
        row_idx = np.concatenate(rows)
        col_idx = np.concatenate(cols)
        data = np.concatenate(values)
        matrix = csr_matrix(
            (data, (row_idx, col_idx)),
            shape=(eligible_graphs, num_colors),
            dtype=np.float64,
        ).tocsc()
        nnz = int(matrix.nnz)

    return PPMIStatistics(
        scaled_graph_probabilities=matrix,
        marginals=marginals,
        total_event_mass=float(eligible_graphs),
        eligible_graphs=int(eligible_graphs),
        graph_feature_nnz=nnz,
    )


def ppmi_for_pairs(
    statistics: PPMIStatistics,
    left: np.ndarray,
    right: np.ndarray,
    *,
    lookup_chunk_size: int = 4096,
) -> np.ndarray:
    """Return exact base-2 PPMI for requested pairs without a dense matrix."""
    left = np.asarray(left, dtype=np.int64)
    right = np.asarray(right, dtype=np.int64)
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("left and right must be aligned 1-D arrays")
    if left.size == 0:
        return np.empty(0, dtype=np.float64)

    num_colors = int(statistics.marginals.size)
    if np.any(left < 0) or np.any(right < 0) or np.any(left >= num_colors) or np.any(right >= num_colors):
        raise ValueError("pair color ID is outside the PPMI vocabulary")
    if statistics.total_event_mass <= 0:
        return np.zeros(left.size, dtype=np.float64)

    # The matrix is symmetric.  Deduplicating unordered requested pairs makes
    # repeated sampled occurrences cheap while keeping lookup memory bounded.
    canonical = np.column_stack([np.minimum(left, right), np.maximum(left, right)])
    unique_pairs, inverse = np.unique(canonical, axis=0, return_inverse=True)
    unique_ppmi = np.zeros(unique_pairs.shape[0], dtype=np.float64)
    chunk_size = max(1, int(lookup_chunk_size))
    matrix = statistics.scaled_graph_probabilities

    for offset in range(0, unique_pairs.shape[0], chunk_size):
        pair_chunk = unique_pairs[offset : offset + chunk_size]
        first = pair_chunk[:, 0]
        second = pair_chunk[:, 1]
        joint = np.asarray(
            matrix[:, first].multiply(matrix[:, second]).sum(axis=0)
        ).reshape(-1)
        denominator = statistics.marginals[first] * statistics.marginals[second]
        valid = (first != second) & (joint > 0) & (denominator > 0)
        ratio = np.zeros(pair_chunk.shape[0], dtype=np.float64)
        ratio[valid] = (
            joint[valid] * statistics.total_event_mass / denominator[valid]
        )
        positive = valid & (ratio > 1.0)
        chunk_ppmi = np.zeros(pair_chunk.shape[0], dtype=np.float64)
        chunk_ppmi[positive] = np.log2(ratio[positive])
        unique_ppmi[offset : offset + pair_chunk.shape[0]] = chunk_ppmi

    return unique_ppmi[inverse]


def _ppmi_cache_fingerprint(
    graph_ids: list[np.ndarray],
    graph_weights: list[np.ndarray],
    *,
    num_colors: int,
) -> str:
    digest = hashlib.sha256()
    digest.update(b"ppmi-distinct-graph-balanced-v1")
    digest.update(np.asarray([num_colors, len(graph_ids)], dtype=np.int64).tobytes())
    for ids, weights in zip(graph_ids, graph_weights):
        ids_array = np.asarray(ids, dtype=np.int64)
        weight_array = np.asarray(weights, dtype=np.float32)
        digest.update(np.asarray([ids_array.size], dtype=np.int64).tobytes())
        digest.update(ids_array.tobytes())
        digest.update(weight_array.tobytes())
    return digest.hexdigest()[:24]


def _load_exhaustive_ppmi_cache(cache_path: Path) -> ExhaustivePPMIPairs:
    required = ["left.npy", "right.npy", "joint.npy", "ppmi.npy", "metadata.json"]
    missing = [name for name in required if not (cache_path / name).exists()]
    if missing:
        raise RuntimeError(f"incomplete exhaustive PPMI cache {cache_path}: missing {missing}")
    metadata = json.loads((cache_path / "metadata.json").read_text(encoding="utf-8"))
    return ExhaustivePPMIPairs(
        left=np.load(cache_path / "left.npy", mmap_mode="r"),
        right=np.load(cache_path / "right.npy", mmap_mode="r"),
        joint=np.load(cache_path / "joint.npy", mmap_mode="r"),
        ppmi=np.load(cache_path / "ppmi.npy", mmap_mode="r"),
        metadata=metadata,
        cache_path=cache_path,
    )


def build_or_load_exhaustive_ppmi_pairs(
    graph_ids: list[np.ndarray],
    graph_weights: list[np.ndarray],
    *,
    num_colors: int,
    cache_root: Path,
) -> ExhaustivePPMIPairs:
    """Enumerate and cache every supported unordered pair with PPMI > 0.

    The sparse product is exact.  A file lock and atomic directory rename let
    concurrent threshold runs safely share one potentially multi-gigabyte
    table without duplicating the expensive multiplication.
    """
    cache_root = cache_root.expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    fingerprint = _ppmi_cache_fingerprint(
        graph_ids,
        graph_weights,
        num_colors=num_colors,
    )
    cache_path = cache_root / fingerprint
    lock_path = cache_root / f"{fingerprint}.lock"

    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        if cache_path.exists():
            return _load_exhaustive_ppmi_cache(cache_path)

        started = time.time()
        statistics = build_ppmi_statistics(
            graph_ids,
            graph_weights,
            num_colors=num_colors,
        )
        joint_matrix = triu(
            statistics.scaled_graph_probabilities.T
            @ statistics.scaled_graph_probabilities,
            k=1,
            format="coo",
        )
        joint_matrix.eliminate_zeros()
        left = joint_matrix.row.astype(
            np.int32 if num_colors < 2**31 else np.int64,
            copy=False,
        )
        right = joint_matrix.col.astype(left.dtype, copy=False)
        joint = joint_matrix.data.astype(np.float64, copy=False)
        denominator = statistics.marginals[left] * statistics.marginals[right]
        ratio = np.zeros(joint.size, dtype=np.float64)
        valid = (joint > 0) & (denominator > 0)
        ratio[valid] = (
            joint[valid] * statistics.total_event_mass / denominator[valid]
        )
        positive = valid & (ratio > 1.0)
        ppmi = np.log2(ratio[positive]).astype(np.float32, copy=False)
        positive_left = left[positive]
        positive_right = right[positive]
        positive_joint = joint[positive].astype(np.float32, copy=False)

        temp_path = Path(
            tempfile.mkdtemp(prefix=f".{fingerprint}.tmp-", dir=str(cache_root))
        )
        try:
            np.save(temp_path / "left.npy", positive_left, allow_pickle=False)
            np.save(temp_path / "right.npy", positive_right, allow_pickle=False)
            np.save(temp_path / "joint.npy", positive_joint, allow_pickle=False)
            np.save(temp_path / "ppmi.npy", ppmi, allow_pickle=False)
            metadata = {
                "fingerprint": fingerprint,
                "formula": "max(log2(C_ij * G / (C_i * C_j)), 0)",
                "event_space": "equal graph mass; graph-local count probabilities; conditioned on distinct colors",
                "num_colors": int(num_colors),
                "eligible_graphs": int(statistics.eligible_graphs),
                "graph_feature_nnz": int(statistics.graph_feature_nnz),
                "all_supported_unordered_pairs": int(joint.size),
                "positive_ppmi_unordered_pairs": int(ppmi.size),
                "left_dtype": str(positive_left.dtype),
                "value_dtype": "float32",
                "build_seconds": float(time.time() - started),
            }
            (temp_path / "metadata.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )
            os.rename(temp_path, cache_path)
        finally:
            if temp_path.exists():
                for child in temp_path.iterdir():
                    child.unlink()
                temp_path.rmdir()
        return _load_exhaustive_ppmi_cache(cache_path)


def _sample_negatives(
    probabilities: torch.Tensor,
    cdf: torch.Tensor | None,
    *,
    count: int,
    num_colors: int,
    generator: torch.Generator,
) -> torch.Tensor:
    if cdf is None:
        return torch.multinomial(
            probabilities,
            num_samples=count,
            replacement=True,
            generator=generator,
        )
    draws = torch.rand(count, dtype=cdf.dtype, device=cdf.device, generator=generator)
    return torch.searchsorted(cdf, draws, right=False).clamp_(max=num_colors - 1)


def train_ppmi_color_embeddings(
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
    ppmi_power: float = 1.0,
) -> tuple[torch.Tensor, dict]:
    """Train color embeddings with PPMI-resampled positives and old negatives."""
    num_colors = int(total_counts.shape[0])
    if num_colors == 0:
        raise RuntimeError("cannot train PPMI WL embeddings without colors")
    if dim <= 0:
        raise ValueError("context embedding dimension must be positive")
    if ppmi_power <= 0:
        raise ValueError("ppmi_power must be positive")

    torch_generator = torch.Generator(device=device)
    torch_generator.manual_seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    embedding = nn.Embedding(num_colors, dim, device=device)
    init_metadata = initialize_soft_wl_embeddings(embedding, init_mode=init_mode)
    initial_dot_metadata = soft_wl_dot_product_stats(embedding, seed=seed + 7919)
    rng = np.random.default_rng(seed)
    statistics = build_ppmi_statistics(
        graph_ids,
        graph_weights,
        num_colors=num_colors,
    )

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
    raw_pair_count = 0
    positive_source_count = 0
    resampled_pair_count = 0
    sampled_ppmi_values: list[np.ndarray] = []
    start = time.time()

    if num_colors > 1 and epochs > 0 and samples_per_graph > 0:
        for _epoch in range(epochs):
            raw_left, raw_right = sample_soft_wl_pairs(
                graph_ids,
                graph_weights,
                samples_per_graph=samples_per_graph,
                rng=rng,
            )
            if raw_left.size == 0:
                break
            raw_pair_count += int(raw_left.size)
            ppmi = ppmi_for_pairs(statistics, raw_left, raw_right)
            positive_indices = np.flatnonzero(ppmi > 0)
            positive_source_count += int(positive_indices.size)
            sampled_ppmi_values.append(ppmi)
            if positive_indices.size == 0:
                continue

            association = np.power(ppmi[positive_indices], float(ppmi_power))
            association = association / association.sum()
            # Preserve the historical number of positives/optimizer work.  A
            # raw occurrence can be selected repeatedly, just as historical
            # with-replacement graph-local sampling can repeat a pair.
            selected = rng.choice(
                positive_indices,
                size=raw_left.size,
                replace=True,
                p=association,
            )
            left = raw_left[selected]
            right = raw_right[selected]
            resampled_pair_count += int(left.size)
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
                    neg = _sample_negatives(
                        neg_probs_t,
                        neg_cdf_t,
                        count=num_neg,
                        num_colors=num_colors,
                        generator=torch_generator,
                    ).view(-1, negative_samples)
                    neg_logits = torch.sum(
                        src_emb.unsqueeze(1) * embedding(neg), dim=-1
                    ) / temp
                    loss = loss - F.logsigmoid(-neg_logits).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_value = float(loss.detach().cpu())

    with torch.no_grad():
        emb = F.normalize(embedding.weight.detach(), dim=-1, eps=1.0e-12)
    final_dot_metadata = soft_wl_dot_product_stats(embedding, seed=seed + 7919)

    all_ppmi = (
        np.concatenate(sampled_ppmi_values)
        if sampled_ppmi_values
        else np.empty(0, dtype=np.float64)
    )
    positive_ppmi = all_ppmi[all_ppmi > 0]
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
        **initial_dot_metadata,
        "training_objective": "ppmi_resampled_positive_sgns",
        "ppmi_formula": "max(log2(C_ij * G / (C_i * C_j)), 0)",
        "ppmi_event_space": "equal graph mass; graph-local count probabilities; conditioned on distinct colors",
        "ppmi_power": float(ppmi_power),
        "ppmi_eligible_graphs": int(statistics.eligible_graphs),
        "ppmi_total_event_mass": float(statistics.total_event_mass),
        "ppmi_graph_feature_nnz": int(statistics.graph_feature_nnz),
        "raw_cooccur_pairs_sampled": int(raw_pair_count),
        "ppmi_positive_source_pairs": int(positive_source_count),
        "ppmi_zero_source_pairs": int(raw_pair_count - positive_source_count),
        "ppmi_positive_fraction": (
            float(positive_source_count / raw_pair_count) if raw_pair_count else 0.0
        ),
        "positive_pairs_sampled": int(resampled_pair_count),
        "sampled_positive_ppmi_mean": (
            float(positive_ppmi.mean()) if positive_ppmi.size else 0.0
        ),
        "sampled_positive_ppmi_median": (
            float(np.median(positive_ppmi)) if positive_ppmi.size else 0.0
        ),
        "sampled_positive_ppmi_max": (
            float(positive_ppmi.max()) if positive_ppmi.size else 0.0
        ),
        "final_loss": float(loss_value),
        "final_random_dot_mean": float(final_dot_metadata["random_dot_mean"]),
        "final_random_dot_std": float(final_dot_metadata["random_dot_std"]),
        "seconds": float(time.time() - start),
    }
    return emb, metadata


def _chunked_active_pair_stats(
    table: ExhaustivePPMIPairs,
    *,
    threshold: float,
    ppmi_power: float,
    chunk_size: int = 2_000_000,
) -> dict:
    active_count = 0
    ppmi_sum = 0.0
    ppmi_max = 0.0
    association_sum = 0.0
    for offset in range(0, int(table.ppmi.size), chunk_size):
        values = np.asarray(table.ppmi[offset : offset + chunk_size], dtype=np.float64)
        joint = np.asarray(table.joint[offset : offset + chunk_size], dtype=np.float64)
        keep = values > threshold
        if not np.any(keep):
            continue
        selected = values[keep]
        active_count += int(selected.size)
        ppmi_sum += float(selected.sum())
        ppmi_max = max(ppmi_max, float(selected.max()))
        association_sum += float(np.sum(joint[keep] * np.power(selected, ppmi_power)))
    return {
        "active_count": int(active_count),
        "ppmi_mean": float(ppmi_sum / active_count) if active_count else 0.0,
        "ppmi_max": float(ppmi_max),
        "association_sum": float(association_sum),
        "association_mean": (
            float(association_sum / active_count) if active_count else 0.0
        ),
    }


def train_exhaustive_ppmi_color_embeddings(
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
    ppmi_power: float,
    ppmi_threshold: float,
    ppmi_cache_dir: Path,
) -> tuple[torch.Tensor, dict]:
    """Optimize every unique pair above a PPMI threshold once per epoch."""
    del samples_per_graph  # Recorded as inapplicable in metadata below.
    num_colors = int(total_counts.shape[0])
    if num_colors == 0:
        raise RuntimeError("cannot train exhaustive PPMI WL embeddings without colors")
    if dim <= 0:
        raise ValueError("context embedding dimension must be positive")
    if ppmi_power <= 0:
        raise ValueError("ppmi_power must be positive")
    if ppmi_threshold < 0:
        raise ValueError("ppmi_threshold must be non-negative")

    start = time.time()
    table = build_or_load_exhaustive_ppmi_pairs(
        graph_ids,
        graph_weights,
        num_colors=num_colors,
        cache_root=ppmi_cache_dir,
    )
    active_stats = _chunked_active_pair_stats(
        table,
        threshold=ppmi_threshold,
        ppmi_power=ppmi_power,
    )

    torch_generator = torch.Generator(device=device)
    torch_generator.manual_seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    embedding = nn.Embedding(num_colors, dim, device=device)
    init_metadata = initialize_soft_wl_embeddings(embedding, init_mode=init_mode)
    initial_dot_metadata = soft_wl_dot_product_stats(embedding, seed=seed + 7919)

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
    association_mean = max(float(active_stats["association_mean"]), 1.0e-20)
    loss_value = 0.0
    optimizer_steps = 0
    processed_pairs = 0
    total_cached_pairs = int(table.ppmi.size)
    block_count = math.ceil(total_cached_pairs / batch_size) if total_cached_pairs else 0

    if active_stats["active_count"] > 0 and epochs > 0:
        for _epoch in range(epochs):
            # Shuffling blocks avoids a huge O(num_pairs) permutation while
            # still changing optimization order across epochs.  Each pair is
            # visited exactly once per epoch.
            block_order = rng.permutation(block_count)
            for block_id in block_order:
                offset = int(block_id) * batch_size
                stop = min(offset + batch_size, total_cached_pairs)
                ppmi_np = np.asarray(table.ppmi[offset:stop], dtype=np.float32)
                keep = ppmi_np > ppmi_threshold
                if not np.any(keep):
                    continue
                local = np.flatnonzero(keep)
                if local.size > 1:
                    local = local[rng.permutation(local.size)]
                left_np = np.asarray(table.left[offset:stop])[local].astype(np.int64, copy=False)
                right_np = np.asarray(table.right[offset:stop])[local].astype(np.int64, copy=False)
                joint_np = np.asarray(table.joint[offset:stop], dtype=np.float32)[local]
                selected_ppmi = ppmi_np[local]
                association_np = joint_np * np.power(selected_ppmi, ppmi_power)

                src = torch.as_tensor(left_np, dtype=torch.long, device=device)
                dst = torch.as_tensor(right_np, dtype=torch.long, device=device)
                association = torch.as_tensor(
                    association_np,
                    dtype=torch.float32,
                    device=device,
                )
                src_emb = embedding(src)
                dst_emb = embedding(dst)
                pos_logits = torch.sum(src_emb * dst_emb, dim=-1) / temp
                per_pair_loss = -F.logsigmoid(pos_logits)
                if negative_samples > 0:
                    num_neg = int(src.numel()) * negative_samples
                    neg = _sample_negatives(
                        neg_probs_t,
                        neg_cdf_t,
                        count=num_neg,
                        num_colors=num_colors,
                        generator=torch_generator,
                    ).view(-1, negative_samples)
                    neg_logits = torch.sum(
                        src_emb.unsqueeze(1) * embedding(neg), dim=-1
                    ) / temp
                    per_pair_loss = per_pair_loss - F.logsigmoid(-neg_logits).mean(dim=1)

                # Dividing by the global mean association makes this an
                # unbiased minibatch gradient of the exact C_ij*PPMI-weighted
                # all-pair objective while keeping a stable learning-rate scale.
                loss = torch.mean(association * per_pair_loss) / association_mean
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_value = float(loss.detach().cpu())
                optimizer_steps += 1
                processed_pairs += int(src.numel())

    with torch.no_grad():
        emb = F.normalize(embedding.weight.detach(), dim=-1, eps=1.0e-12)
    final_dot_metadata = soft_wl_dot_product_stats(embedding, seed=seed + 7919)
    metadata = {
        "num_colors": num_colors,
        "dim": int(dim),
        "epochs": int(epochs),
        "samples_per_graph": None,
        "negative_samples": int(negative_samples),
        "negative_sampler": negative_sampler,
        "batch_size": int(batch_size),
        "lr": float(lr),
        "temperature": float(temperature),
        "weight_decay": float(weight_decay),
        "seed": int(seed),
        "device": str(device),
        **init_metadata,
        **initial_dot_metadata,
        "training_objective": "exhaustive_ppmi_weighted_positive_sgns",
        "ppmi_formula": "max(log2(C_ij * G / (C_i * C_j)), 0)",
        "ppmi_event_space": "equal graph mass; graph-local count probabilities; conditioned on distinct colors",
        "ppmi_pair_weight": "C_ij * PPMI_ij ** ppmi_power",
        "ppmi_power": float(ppmi_power),
        "ppmi_threshold": float(ppmi_threshold),
        "all_supported_unordered_pairs": int(
            table.metadata["all_supported_unordered_pairs"]
        ),
        "all_positive_ppmi_unordered_pairs": total_cached_pairs,
        "threshold_active_unordered_pairs": int(active_stats["active_count"]),
        "threshold_active_fraction_of_positive": (
            float(active_stats["active_count"] / total_cached_pairs)
            if total_cached_pairs
            else 0.0
        ),
        "active_ppmi_mean": float(active_stats["ppmi_mean"]),
        "active_ppmi_max": float(active_stats["ppmi_max"]),
        "active_association_sum": float(active_stats["association_sum"]),
        "unique_pairs_processed_per_epoch": int(active_stats["active_count"]),
        "positive_pairs_processed_total": int(processed_pairs),
        "optimizer_steps": int(optimizer_steps),
        "ppmi_cache_path": str(table.cache_path),
        "ppmi_cache_build_seconds": float(table.metadata["build_seconds"]),
        "final_loss": float(loss_value),
        "final_random_dot_mean": float(final_dot_metadata["random_dot_mean"]),
        "final_random_dot_std": float(final_dot_metadata["random_dot_std"]),
        "seconds": float(time.time() - start),
    }
    return emb, metadata


def install_ppmi_builder(args: argparse.Namespace) -> None:
    """Patch only this process's historical base-embedding hook."""
    historical_builder = historical_context.build_base_embeddings

    def build_base_embeddings_with_ppmi(
        graph_ids: list[np.ndarray],
        graph_weights: list[np.ndarray],
        total_counts: np.ndarray,
        *,
        variant,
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
        if variant.base_mode != "cooccur" or args.base_objective == "cooccur":
            emb, metadata = historical_builder(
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
            metadata.update(
                {
                    "ppmi_applied": False,
                    "training_objective": (
                        "historical_pair_sgns_control"
                        if variant.base_mode == "cooccur"
                        else "historical_random_noop_control"
                    ),
                }
            )
            return emb, metadata

        trainer = (
            train_exhaustive_ppmi_color_embeddings
            if args.positive_pair_mode == "exhaustive"
            else train_ppmi_color_embeddings
        )
        extra_kwargs = (
            {
                "ppmi_threshold": args.ppmi_threshold,
                "ppmi_cache_dir": args.ppmi_cache_dir,
            }
            if args.positive_pair_mode == "exhaustive"
            else {}
        )
        emb, metadata = trainer(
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
            ppmi_power=args.ppmi_power,
            **extra_kwargs,
        )
        metadata["base_mode"] = "ppmi"
        metadata["ppmi_applied"] = True
        return emb, metadata

    historical_context.build_base_embeddings = build_base_embeddings_with_ppmi


def parse_args() -> argparse.Namespace:
    ppmi_parser = argparse.ArgumentParser(add_help=False)
    ppmi_parser.add_argument(
        "--base-objective",
        choices=["ppmi", "cooccur"],
        default="ppmi",
        help="Run the new PPMI positives or an exact historical control.",
    )
    ppmi_parser.add_argument(
        "--ppmi-power",
        type=float,
        default=1.0,
        help="Exponent applied to positive PPMI when resampling raw occurrences.",
    )
    ppmi_parser.add_argument(
        "--positive-pair-mode",
        choices=["sampled", "exhaustive"],
        default="sampled",
        help="Use the historical sampling budget or optimize every unique PPMI pair.",
    )
    ppmi_parser.add_argument(
        "--ppmi-threshold",
        type=float,
        default=0.0,
        help="In exhaustive mode, retain only unique pairs with PPMI above this many bits.",
    )
    ppmi_parser.add_argument(
        "--ppmi-cache-dir",
        type=Path,
        default=CONTEXT_DIR / "cache/ppmi_pairs",
        help="Shared memory-mapped cache for exhaustive all-pair tables.",
    )
    ppmi_args, historical_argv = ppmi_parser.parse_known_args()
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], *historical_argv]
        args = historical_runner.parse_args()
    finally:
        sys.argv = original_argv
    if ppmi_args.ppmi_power <= 0:
        raise ValueError("--ppmi-power must be > 0")
    if ppmi_args.ppmi_threshold < 0:
        raise ValueError("--ppmi-threshold must be >= 0")
    if args.jobs != 1:
        raise ValueError(
            "this isolated runner requires --jobs 1; launch dataset processes externally for parallelism"
        )
    args.base_objective = ppmi_args.base_objective
    args.ppmi_power = float(ppmi_args.ppmi_power)
    args.positive_pair_mode = ppmi_args.positive_pair_mode
    args.ppmi_threshold = float(ppmi_args.ppmi_threshold)
    args.ppmi_cache_dir = ppmi_args.ppmi_cache_dir
    args.use_best_gnn_configs = True
    return args


def main() -> None:
    args = parse_args()
    install_ppmi_builder(args)
    run_dir = args.runs_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "runner": str(Path(__file__).resolve()),
        "historical_runner": str(Path(historical_runner.__file__).resolve()),
        "best_gnn_config_csv": str(args.best_gnn_config_csv),
        "base_objective": args.base_objective,
        "ppmi_power": args.ppmi_power,
        "positive_pair_mode": args.positive_pair_mode,
        "ppmi_threshold": args.ppmi_threshold,
        "ppmi_cache_dir": str(args.ppmi_cache_dir),
        "formula": "max(log2(C_ij * G / (C_i * C_j)), 0)",
        "scope": "historical cooccur bases only; random bases are no-op controls unless --context-base-mode cooccur is set",
    }
    (run_dir / "ppmi_experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    historical_runner.run_sequential(args)


if __name__ == "__main__":
    main()
