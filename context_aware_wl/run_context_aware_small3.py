#!/usr/bin/env python3
"""Isolated context-aware WLCL experiments for the three smallest datasets.

This file intentionally lives outside ``scripts/`` so the original WLCL code is
left untouched. It reuses the existing data/training helpers, but implements the
new context-aware WL matching kernels here.
"""
from __future__ import annotations

import argparse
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
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from train_gin_gine_wl_node_labels import (  # noqa: E402
    analyze_kernel,
    build_labeled_graph,
    compute_class_scalers,
    compute_hard_threshold,
    covariance_matrix,
    graph_size,
    index_wl_feature_counts,
    label_distribution,
    pair_feature_bundle,
    plot_wl_covariances,
    preprocess_data_list,
    resolve_soft_wl_device,
    seed_everything,
    soft_wl_dot_product_stats,
    structural_stats,
    train_soft_wl_color_embeddings,
    train_variant,
    wl1_features,
    wl2_features,
)


SMALL3_PRESETS = {
    "MUTAG": {
        "model": "dgcnn",
        "h1": 2,
        "h2": 4,
        "mask": [0, 2, 3],
        "note": "Current best small-run encoder setting uses DGCNN+soft WL.",
    },
    "PTC_MR": {
        "model": "gin",
        "h1": 1,
        "h2": 1,
        "mask": [1, 2, 4, 5, 6, 10, 11, 12, 14],
        "note": "Current best GIN WLCL setting from BEST_OUR_MODEL_HYPERPARAMETERS.md.",
    },
    "BZR": {
        "model": "gin",
        "h1": 6,
        "h2": 5,
        "mask": [7, 10, 32, 50],
        "note": "Current best GIN WLCL setting from BEST_OUR_MODEL_HYPERPARAMETERS.md.",
    },
}


@dataclass(frozen=True)
class ContextKernelVariant:
    name: str
    base_mode: str
    context_weight: float
    scalar_weight: float
    use_idf: bool
    count_power: float
    old_soft_blend: float
    scale: str
    description: str


CONTEXT_KERNEL_VARIANTS = {
    "ca_random_graph": ContextKernelVariant(
        name="ca_random_graph",
        base_mode="random",
        context_weight=0.50,
        scalar_weight=0.10,
        use_idf=False,
        count_power=1.0,
        old_soft_blend=0.0,
        scale="cosine01",
        description="Context-aware graph-color embeddings with random base color vectors.",
    ),
    "ca_cooccur_graph": ContextKernelVariant(
        name="ca_cooccur_graph",
        base_mode="cooccur",
        context_weight=0.50,
        scalar_weight=0.10,
        use_idf=False,
        count_power=1.0,
        old_soft_blend=0.0,
        scale="cosine01",
        description="Context-aware graph-color embeddings using the old co-occurrence-trained base vectors.",
    ),
    "ca_tfidf_cooccur": ContextKernelVariant(
        name="ca_tfidf_cooccur",
        base_mode="cooccur",
        context_weight=0.65,
        scalar_weight=0.15,
        use_idf=True,
        count_power=0.75,
        old_soft_blend=0.0,
        scale="cosine01",
        description="Co-occurrence base plus stronger graph context and TF-IDF-style color weighting.",
    ),
    "ca_cooccur_blend": ContextKernelVariant(
        name="ca_cooccur_blend",
        base_mode="cooccur",
        context_weight=0.55,
        scalar_weight=0.10,
        use_idf=True,
        count_power=0.75,
        old_soft_blend=0.35,
        scale="cosine01",
        description="Context-aware kernel blended with the original co-occurrence soft matching kernel.",
    ),
}


def stable_offset(text: str) -> int:
    value = 0
    for char in text:
        value = (value * 131 + ord(char)) % 1_000_003
    return value


def safe_name(name: str) -> str:
    return name.lower().replace("-", "_")


def write_csv(path: Path, rows: list[dict]) -> None:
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


def make_train_args(args: argparse.Namespace, preset: dict, node_label_mask_name: str) -> SimpleNamespace:
    return SimpleNamespace(
        affinity_dropout=args.affinity_dropout,
        affinity_hidden_dim=args.affinity_hidden_dim,
        affinity_mode="fixed",
        affinity_supervision_weight=0.0,
        learn_order_scalars=True,
        batch_size=args.batch_size,
        contrastive_tau=args.contrastive_tau,
        contrastive_weight=args.contrastive_weight,
        cv_folds=args.cv_folds,
        cv_fold_index=None,
        cv_protocol=args.cv_protocol,
        dropout=args.dropout,
        epochs=args.epochs,
        hard_logit_boost=args.hard_logit_boost,
        hard_margin=args.hard_margin,
        hard_margin_weight=args.hard_margin_weight,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        lr_decay_gamma=args.lr_decay_gamma,
        lr_decay_step=args.lr_decay_step,
        node_label_mask_name=node_label_mask_name,
        node_label_mask_scope=args.node_label_mask_scope,
        wl_node_label_mask_name=node_label_mask_name if args.node_label_mask_scope in {"both", "wl"} else "none",
        gin_node_label_mask_name=node_label_mask_name if args.node_label_mask_scope in {"both", "gin"} else "none",
        num_layers=args.num_layers,
        pooling=args.pooling,
        projection_dim=args.projection_dim,
        save_models=False,
        seed=args.seed,
        sortpool_k=args.sortpool_k,
        splits=args.splits,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        weight_decay=args.weight_decay,
        wl_tau=args.wl_tau,
    )


def build_sparse_count_tensor(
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


def color_document_frequencies(graph_ids: list[np.ndarray], num_colors: int) -> np.ndarray:
    df = np.zeros(num_colors, dtype=np.float32)
    for ids in graph_ids:
        if ids.size:
            df[np.unique(ids)] += 1.0
    return df


def random_unit_embeddings(num_colors: int, dim: int, seed: int, device: torch.device) -> tuple[torch.Tensor, dict]:
    if num_colors <= 0:
        raise RuntimeError("cannot build color embeddings without colors")
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    emb = torch.randn((num_colors, dim), generator=generator, device=device)
    emb = F.normalize(emb, dim=-1, eps=1.0e-12)
    pseudo = torch.nn.Embedding(num_colors, dim, device=device)
    with torch.no_grad():
        pseudo.weight.copy_(emb)
    dot_info = soft_wl_dot_product_stats(pseudo, seed=seed + 7919)
    return emb, {
        "base_mode": "random",
        "num_colors": int(num_colors),
        "dim": int(dim),
        "seed": int(seed),
        "training": "none",
        **dot_info,
    }


def build_base_embeddings(
    graph_ids: list[np.ndarray],
    graph_weights: list[np.ndarray],
    total_counts: np.ndarray,
    *,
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
) -> tuple[torch.Tensor, dict]:
    if variant.base_mode == "cooccur":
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
        metadata["base_mode"] = "cooccur"
        return emb, metadata
    if variant.base_mode == "random":
        return random_unit_embeddings(int(total_counts.shape[0]), dim, seed, device)
    raise ValueError(f"unknown context base mode: {variant.base_mode}")


def scale_context_dot(dot: torch.Tensor, *, scale: str) -> tuple[torch.Tensor, dict]:
    n = int(dot.size(0))
    eye = torch.eye(n, dtype=torch.bool, device=dot.device)
    if scale == "cosine01":
        kernel = ((dot + 1.0) * 0.5).clamp(0.0, 1.0)
        info = {"scale": scale, "threshold_tau": math.nan}
    elif scale == "threshold":
        off_diag = dot[~eye]
        if off_diag.numel() == 0:
            tau = 0.0
        else:
            tau = float((off_diag.mean() + off_diag.std(unbiased=False)).detach().cpu())
        denom = max(1.0e-6, 1.0 - tau)
        kernel = F.relu((dot - tau) / denom).clamp(0.0, 1.0)
        info = {"scale": scale, "threshold_tau": tau}
    else:
        raise ValueError(f"unknown context scale: {scale}")
    kernel.fill_diagonal_(1.0)
    return kernel, info


PAIRWISE_COLOR_KERNELS = (
    "graph_sum",
    "pair_linear",
    "pair_shifted_linear",
    "pair_shifted_quadratic",
    "pair_squared",
)


def pairwise_color_dot_kernel(
    graph_tokens: list[torch.Tensor],
    graph_weights: list[torch.Tensor],
    *,
    mode: str,
) -> tuple[torch.Tensor, dict]:
    """Aggregate a processed dot product over every cross-graph color pair.

    The implementation uses exact finite-dimensional feature maps instead of
    materializing each potentially huge color-pair matrix.  If ``p_G(c)`` is
    a color weight and each ``z_G(c)`` is unit normalized, the returned matrix
    is the self-kernel-normalized version of

      sum_{c in G, d in H} p_G(c) p_H(d) f(z_G(c)^T z_H(d)).

    This is algebraically identical to explicit all-pairs evaluation for every
    supported ``mode``.
    """
    if mode not in PAIRWISE_COLOR_KERNELS or mode == "graph_sum":
        raise ValueError(
            f"pairwise color-dot mode must be one of {PAIRWISE_COLOR_KERNELS[1:]}; got {mode!r}"
        )
    if len(graph_tokens) != len(graph_weights):
        raise ValueError("graph token and weight lists must have equal length")
    if not graph_tokens:
        raise ValueError("cannot build a pairwise color kernel without graphs")

    dim = int(graph_tokens[0].size(1))
    representations: list[torch.Tensor] = []
    for tokens, weights in zip(graph_tokens, graph_weights):
        if tokens.ndim != 2 or int(tokens.size(1)) != dim:
            raise ValueError("all graph token matrices must have shape [num_colors, dim]")
        if weights.ndim != 1 or int(weights.numel()) != int(tokens.size(0)):
            raise ValueError("each color-weight vector must align with its graph token matrix")
        weights = weights.to(dtype=tokens.dtype, device=tokens.device)
        mass = weights.sum().reshape(1)
        first = torch.sum(weights.unsqueeze(1) * tokens, dim=0)
        if mode == "pair_linear":
            representation = first
        elif mode == "pair_shifted_linear":
            # A global factor 1/sqrt(2) cancels during self normalization.
            representation = torch.cat([first, mass], dim=0)
        else:
            weighted_tokens = tokens * weights.clamp_min(0.0).sqrt().unsqueeze(1)
            second = torch.matmul(weighted_tokens.t(), weighted_tokens).reshape(-1)
            if mode == "pair_shifted_quadratic":
                # Feature map for (1 + dot)^2 / 4.  The common 1/2 factor
                # cancels during self normalization.
                representation = torch.cat([second, math.sqrt(2.0) * first, mass], dim=0)
            else:  # pair_squared
                representation = second
        representations.append(representation)

    stacked = torch.stack(representations, dim=0)
    stacked = F.normalize(stacked, dim=-1, eps=1.0e-12)
    kernel = torch.matmul(stacked, stacked.t()).clamp(-1.0, 1.0)
    kernel = (kernel + kernel.t()) * 0.5
    if mode != "pair_linear":
        kernel = kernel.clamp(0.0, 1.0)
    kernel.fill_diagonal_(1.0)
    formulas = {
        "pair_linear": "f(s)=s",
        "pair_shifted_linear": "f(s)=(1+s)/2",
        "pair_shifted_quadratic": "f(s)=((1+s)/2)^2",
        "pair_squared": "f(s)=s^2",
    }
    return kernel, {
        "mode": mode,
        "pair_transform": formulas[mode],
        "aggregation": "sum_cd weight_G(c)*weight_H(d)*f(dot(z_G(c),z_H(d)))",
        "normalization": "K(G,H)/sqrt(K(G,G)*K(H,H))",
        "implementation": "exact finite-dimensional first/second-moment feature map",
        "feature_dim": int(stacked.size(1)),
    }


def context_aware_wl_kernel_from_features(
    features: list[dict[tuple[int, int], int]],
    *,
    variant: ContextKernelVariant,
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
    init_mode: str,
    color_pair_kernel: str = "graph_sum",
) -> tuple[np.ndarray, np.ndarray, dict]:
    graph_ids, graph_weights, total_counts, color_keys = index_wl_feature_counts(features)
    num_graphs = len(features)
    num_colors = int(total_counts.shape[0])
    if num_colors == 0:
        raise RuntimeError("cannot build a context-aware WL kernel without colors")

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
    counts = build_sparse_count_tensor(graph_ids, graph_weights, num_colors=num_colors, device=device)
    graph_sum = torch.sparse.mm(counts, base_emb)
    graph_totals = torch.tensor(
        [float(np.sum(weights)) for weights in graph_weights],
        dtype=torch.float32,
        device=device,
    ).clamp_min(1.0e-12)
    base_graph_repr = F.normalize(graph_sum, dim=-1, eps=1.0e-12)
    base_dot = torch.matmul(base_graph_repr, base_graph_repr.t()).clamp(-1.0, 1.0)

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

    if color_pair_kernel not in PAIRWISE_COLOR_KERNELS:
        raise ValueError(
            f"unknown color-pair kernel {color_pair_kernel!r}; available={PAIRWISE_COLOR_KERNELS}"
        )
    graph_repr = torch.zeros((num_graphs, dim), dtype=torch.float32, device=device)
    graph_tokens: list[torch.Tensor] = []
    graph_token_weights: list[torch.Tensor] = []
    max_count = max(1.0, max((float(np.max(weights)) if weights.size else 0.0) for weights in graph_weights))
    log_count_denom = math.log1p(max_count)
    for graph_idx, (ids_np, weights_np) in enumerate(zip(graph_ids, graph_weights)):
        if ids_np.size == 0:
            if color_pair_kernel != "graph_sum":
                graph_tokens.append(torch.empty((0, dim), dtype=torch.float32, device=device))
                graph_token_weights.append(torch.empty((0,), dtype=torch.float32, device=device))
            continue
        ids = torch.tensor(ids_np, dtype=torch.long, device=device)
        weights = torch.tensor(weights_np, dtype=torch.float32, device=device)
        self_emb = base_emb[ids]
        total = graph_totals[graph_idx]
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
        graph_repr[graph_idx] = (row_weights.unsqueeze(1) * token).sum(dim=0)
        if color_pair_kernel != "graph_sum":
            graph_tokens.append(token)
            graph_token_weights.append(row_weights)

    graph_repr = F.normalize(graph_repr, dim=-1, eps=1.0e-12)
    graph_sum_dot = torch.matmul(graph_repr, graph_repr.t()).clamp(-1.0, 1.0)
    if color_pair_kernel == "graph_sum":
        context_dot = graph_sum_dot
        context_kernel, scale_info = scale_context_dot(context_dot, scale=variant.scale)
    else:
        context_dot, pair_info = pairwise_color_dot_kernel(
            graph_tokens,
            graph_token_weights,
            mode=color_pair_kernel,
        )
        if color_pair_kernel == "pair_linear":
            # This path is an explicit algebraic check of the existing
            # weighted-sum implementation, including its final scale.
            context_kernel, scale_info = scale_context_dot(context_dot, scale=variant.scale)
        else:
            context_kernel = context_dot.clone()
            scale_info = {
                "scale": "pairwise_self_normalized",
                "threshold_tau": math.nan,
                **pair_info,
            }

    old_soft_kernel = None
    if variant.old_soft_blend > 0:
        tau = float(base_metadata.get("match_threshold_tau", 1.0 / math.sqrt(float(dim))))
        denom = max(1.0e-6, 1.0 - tau)
        old_soft_kernel = F.relu((base_dot - tau) / denom).clamp(0.0, 1.0)
        old_soft_kernel.fill_diagonal_(1.0)
        blend = float(np.clip(variant.old_soft_blend, 0.0, 1.0))
        context_kernel = ((1.0 - blend) * context_kernel + blend * old_soft_kernel).clamp(0.0, 1.0)
        context_kernel.fill_diagonal_(1.0)

    context_kernel = (float(alpha) * context_kernel).clamp(0.0, 1.0)
    context_kernel.fill_diagonal_(1.0)
    metadata = {
        "variant": variant.name,
        "description": variant.description,
        "num_colors": int(num_colors),
        "dim": int(dim),
        "alpha": float(alpha),
        "base_mode": variant.base_mode,
        "context_weight": float(variant.context_weight),
        "scalar_weight": float(variant.scalar_weight),
        "use_idf": bool(variant.use_idf),
        "count_power": float(variant.count_power),
        "old_soft_blend": float(variant.old_soft_blend),
        "scale": variant.scale,
        "color_pair_kernel": color_pair_kernel,
        "context_scale": scale_info,
        "base_metadata": base_metadata,
        "graph_embedding": "s_G = normalize(sum_c w_G(c) normalize(e_c + lambda ctx_{G,-c} + rho scalar(c,G)))",
        "match_score": (
            "K(G,H)=self_normalize(sum_c,d w_G(c)w_H(d) f(z_{c,G}^T z_{d,H}))"
            if color_pair_kernel != "graph_sum"
            else "K(G,H)=sum_c,d w_G(c)w_H(d) z_{c,G}^T z_{d,H} after graph-level normalization"
        ),
        "graph_feature_nnz": int(sum(ids.size for ids in graph_ids)),
        "color_round_max": float(max_round),
        "mean_idf": float(np.mean(idf)) if idf.size else math.nan,
    }
    if old_soft_kernel is not None:
        metadata["old_soft_kernel_mean"] = float(old_soft_kernel[~torch.eye(num_graphs, dtype=torch.bool, device=device)].mean().detach().cpu()) if num_graphs > 1 else math.nan
    return (
        context_dot.detach().cpu().numpy().astype(np.float32),
        context_kernel.detach().cpu().numpy().astype(np.float32),
        metadata,
    )


def build_context_wl_bundle(
    *,
    dataset: TUDataset,
    selected: np.ndarray,
    labels: np.ndarray,
    dataset_name: str,
    preset: dict,
    kernel_variant: ContextKernelVariant,
    node_label_mask: set[int],
    graphs: list[dict] | None,
    stats: np.ndarray | None,
    stat_names: list[str] | None,
    stat_summaries: list[dict[str, float]] | None,
    features_by_order: dict[int, list[dict[tuple[int, int], int]]] | None,
    args: argparse.Namespace,
    soft_device: torch.device,
    out_prefix: Path,
) -> dict:
    if graphs is None:
        graphs = [build_labeled_graph(dataset[int(i)], node_label_mask=node_label_mask) for i in selected]
    if stats is None or stat_names is None or stat_summaries is None:
        stats, stat_names, stat_summaries = structural_stats(graphs)
    graph_sizes = np.asarray([graph_size(graph) for graph in graphs], dtype=np.int64)
    if features_by_order is None:
        features_by_order = {
            1: wl1_features(graphs, int(preset["h1"])),
            2: wl2_features(graphs, int(preset["h2"])),
        }

    kernels: list[np.ndarray] = []
    raw_kernels: list[np.ndarray] = []
    kernel_names: list[str] = []
    kernel_pair_masks: list[np.ndarray] = []
    analyses: dict[str, dict] = {}
    covariances: dict[str, dict] = {}
    per_order_metadata: dict[str, dict] = {}

    for order in [1, 2]:
        start = time.time()
        raw_kernel, norm_kernel, info = context_aware_wl_kernel_from_features(
            features_by_order[order],
            variant=kernel_variant,
            dim=args.context_dim,
            alpha=args.context_alpha,
            epochs=args.soft_wl_epochs,
            samples_per_graph=args.soft_wl_samples_per_graph,
            negative_samples=args.soft_wl_negatives,
            batch_size=args.soft_wl_batch_size,
            lr=args.soft_wl_lr,
            temperature=args.soft_wl_temperature,
            weight_decay=args.soft_wl_weight_decay,
            seed=args.seed + stable_offset(kernel_variant.name) + order * 1009,
            device=soft_device,
            init_mode=args.soft_wl_init_mode,
        )
        info["seconds_total"] = float(time.time() - start)
        name = f"{kernel_variant.name} {order}-WL h={preset[f'h{order}']}"
        kernels.append(norm_kernel)
        raw_kernels.append(raw_kernel)
        kernel_names.append(name)
        pair_mask = np.ones_like(norm_kernel, dtype=bool)
        kernel_pair_masks.append(pair_mask)
        analyses[name] = analyze_kernel(norm_kernel, labels, name, pair_mask=pair_mask)
        classes, cov = covariance_matrix(norm_kernel, labels, pair_mask=pair_mask)
        covariances[name] = {"classes": classes.astype(int).tolist(), "matrix": cov.tolist()}
        per_order_metadata[str(order)] = info
        print(
            f"{dataset_name}/{kernel_variant.name}: finished context-aware {order}-WL "
            f"h={preset[f'h{order}']} in {info['seconds_total']:.1f}s",
            flush=True,
        )

    informative_scores, class_scalers = compute_class_scalers(kernels, labels, kernel_pair_masks=kernel_pair_masks)
    hard_thresholds = compute_hard_threshold(
        kernels,
        labels,
        class_scalers,
        quantile=args.hard_quantile,
        kernel_pair_masks=kernel_pair_masks,
    )
    pair_features_raw, pair_features, pair_feature_names = pair_feature_bundle(kernels, kernel_names, stats, stat_names)

    npz_path = out_prefix.with_suffix(".npz")
    metadata_path = out_prefix.with_suffix(".json")
    png_path = out_prefix.with_name(f"wl_cov_{safe_name(dataset_name)}_{kernel_variant.name}").with_suffix(".png")
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        ids=selected,
        labels=labels,
        orders=np.asarray([1, 2], dtype=int),
        kernel_names=np.asarray(kernel_names),
        informative_scores=informative_scores,
        class_scalers=class_scalers,
        class_weights=class_scalers,
        hard_thresholds=hard_thresholds,
        pair_features=pair_features,
        pair_features_raw=pair_features_raw,
        pair_feature_names=np.asarray(pair_feature_names),
        kernel_pair_masks=np.stack(kernel_pair_masks, axis=0).astype(bool),
        graph_structural_stats=stats,
        graph_structural_stat_names=np.asarray(stat_names),
        K_1wl=raw_kernels[0],
        Knorm_1wl=kernels[0],
        K_2wl=raw_kernels[1],
        Knorm_2wl=kernels[1],
    )
    plot_wl_covariances(covariances, dataset_name, png_path)

    metadata = {
        "dataset": dataset_name,
        "preset": preset,
        "orders": [1, 2],
        "kernel_names": kernel_names,
        "context_kernel_variant": asdict(kernel_variant),
        "h": {"1": int(preset["h1"]), "2": int(preset["h2"])},
        "node_label_mask": sorted(int(item) for item in node_label_mask),
        "label_distribution": label_distribution(labels),
        "graph_size": {
            "min": int(np.min(graph_sizes)),
            "max": int(np.max(graph_sizes)),
            "mean": float(np.mean(graph_sizes)),
        },
        "hard_quantile": float(args.hard_quantile),
        "hard_thresholds": hard_thresholds.tolist(),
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
        "per_order": per_order_metadata,
        "npz": str(npz_path),
        "covariance_png": str(png_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {
        "kernels": kernels,
        "orders": [1, 2],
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


def summarize(rows: list[dict]) -> list[dict]:
    summary_rows: list[dict] = []
    for dataset in sorted({row["dataset"] for row in rows}):
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        best = max(dataset_rows, key=lambda item: (float(item["test_acc_mean"]), -float(item["test_acc_std"])))
        scores = np.asarray([float(row["test_acc_mean"]) for row in dataset_rows], dtype=float)
        summary_rows.append(
            {
                "dataset": dataset,
                "runs": len(dataset_rows),
                "best_kernel_variant": best["kernel_variant"],
                "best_model": best["model"],
                "best_h1": best["h1"],
                "best_h2": best["h2"],
                "best_mask": best["node_label_mask_values"],
                "best_test_acc_mean": float(best["test_acc_mean"]),
                "best_test_acc_std": float(best["test_acc_std"]),
                "mean_test_acc": float(np.mean(scores)),
                "median_test_acc": float(np.median(scores)),
            }
        )
    return summary_rows


def write_report(out_dir: Path, args: argparse.Namespace, rows: list[dict], summary_rows: list[dict], failures: list[dict]) -> Path:
    report_path = out_dir / "CONTEXT_AWARE_WL_REPORT.md"
    lines = [
        "# Context-Aware WL Small3 Report",
        "",
        "This run is isolated under `context_aware_wl/` and does not overwrite the original WLCL scripts.",
        "",
        "## Configuration",
        "",
        f"- Datasets: {', '.join(args.datasets)}",
        f"- Kernel variants: {', '.join(args.variants)}",
        f"- Epochs/folds: {args.epochs}/{args.cv_folds}",
        f"- Seed: {args.seed}",
        f"- Context dim/alpha: {args.context_dim}/{args.context_alpha}",
        f"- Soft base epochs/samples/negatives/init: {args.soft_wl_epochs}/{args.soft_wl_samples_per_graph}/{args.soft_wl_negatives}/{args.soft_wl_init_mode}",
        "",
        "## Variant Ideas",
        "",
    ]
    for name in args.variants:
        variant = CONTEXT_KERNEL_VARIANTS[name]
        lines.append(f"- `{name}`: {variant.description}")
    lines.extend(
        [
            "",
            "## Best By Dataset",
            "",
            "| Dataset | Runs | Best Kernel | Model | h1 | h2 | Mask | Test Acc |",
            "|---|---:|---|---|---:|---:|---|---:|",
        ]
    )
    for row in summary_rows:
        lines.append(
            f"| {row['dataset']} | {row['runs']} | {row['best_kernel_variant']} | {row['best_model']} | "
            f"{row['best_h1']} | {row['best_h2']} | `{row['best_mask']}` | "
            f"{row['best_test_acc_mean']:.4f} +/- {row['best_test_acc_std']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## All Runs",
            "",
            "| Dataset | Kernel | Model | h1 | h2 | Mask | Test Acc | Val Acc | Seconds | WL Cache |",
            "|---|---|---|---:|---:|---|---:|---:|---:|---|",
        ]
    )
    for row in sorted(rows, key=lambda item: (item["dataset"], item["kernel_variant"])):
        lines.append(
            f"| {row['dataset']} | {row['kernel_variant']} | {row['model']} | {row['h1']} | {row['h2']} | "
            f"`{row['node_label_mask_values']}` | "
            f"{float(row['test_acc_mean']):.4f} +/- {float(row['test_acc_std']):.4f} | "
            f"{float(row['val_acc_mean']):.4f} +/- {float(row['val_acc_std']):.4f} | "
            f"{float(row['train_seconds']):.1f} | `{row['wl_npz']}` |"
        )
    if failures:
        lines.extend(["", "## Failures", ""])
        for failure in failures:
            lines.append(f"- {failure['dataset']}/{failure.get('kernel_variant', 'NA')}: {failure['message']}")
    lines.extend(
        [
            "",
            "## Output Files",
            "",
            f"- Results CSV: `{(out_dir / 'context_aware_results.csv').as_posix()}`",
            f"- Summary CSV: `{(out_dir / 'context_aware_summary.csv').as_posix()}`",
            f"- Results JSON: `{(out_dir / 'context_aware_results.json').as_posix()}`",
            f"- This report: `{report_path.as_posix()}`",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=list(SMALL3_PRESETS))
    parser.add_argument("--variants", nargs="*", default=list(CONTEXT_KERNEL_VARIANTS))
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/TUDataset")
    parser.add_argument("--runs-dir", type=Path, default=Path(__file__).resolve().parent / "runs")
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-protocol", choices=["nested", "paper"], default="nested")
    parser.add_argument("--splits", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--pooling", choices=["auto", "add", "mean"], default="auto")
    parser.add_argument("--sortpool-k", type=int, default=30)
    parser.add_argument("--projection-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr-decay-step", type=int, default=50)
    parser.add_argument("--lr-decay-gamma", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--degree-cap", type=int, default=100)
    parser.add_argument("--feature-policy", choices=["auto", "gin-paper", "degree", "constant", "provided"], default="gin-paper")
    parser.add_argument("--node-label-mask-scope", choices=["both", "wl", "gin"], default="both")
    parser.add_argument("--context-dim", type=int, default=128)
    parser.add_argument("--context-alpha", type=float, default=1.0)
    parser.add_argument("--soft-wl-epochs", type=int, default=5)
    parser.add_argument("--soft-wl-samples-per-graph", type=int, default=64)
    parser.add_argument("--soft-wl-negatives", type=int, default=5)
    parser.add_argument("--soft-wl-batch-size", type=int, default=65536)
    parser.add_argument("--soft-wl-lr", type=float, default=0.01)
    parser.add_argument("--soft-wl-temperature", type=float, default=1.0)
    parser.add_argument("--soft-wl-weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--soft-wl-init-mode", choices=["normal", "equal", "simplex", "orthogonal"], default="normal")
    parser.add_argument("--soft-wl-device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--contrastive-weight", type=float, default=0.1)
    parser.add_argument("--contrastive-tau", type=float, default=0.2)
    parser.add_argument("--wl-tau", type=float, default=0.2)
    parser.add_argument("--hard-quantile", type=float, default=0.9)
    parser.add_argument("--hard-logit-boost", type=float, default=1.0)
    parser.add_argument("--hard-margin", type=float, default=0.0)
    parser.add_argument("--hard-margin-weight", type=float, default=1.0)
    parser.add_argument("--affinity-hidden-dim", type=int, default=32)
    parser.add_argument("--affinity-dropout", type=float, default=0.1)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--no-cuda", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    unknown_datasets = [name for name in args.datasets if name not in SMALL3_PRESETS]
    if unknown_datasets:
        raise ValueError(f"unknown preset dataset(s): {unknown_datasets}; known={sorted(SMALL3_PRESETS)}")
    unknown_variants = [name for name in args.variants if name not in CONTEXT_KERNEL_VARIANTS]
    if unknown_variants:
        raise ValueError(f"unknown context kernel variant(s): {unknown_variants}; known={sorted(CONTEXT_KERNEL_VARIANTS)}")

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    soft_device = resolve_soft_wl_device(args.soft_wl_device, args.no_cuda)
    run_name = args.run_name or time.strftime("small3_context_aware_%Y%m%d_%H%M%S")
    out_dir = args.runs_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    failures: list[dict] = []
    run_config = {
        "args": vars(args),
        "device": str(device),
        "soft_device": str(soft_device),
        "presets": SMALL3_PRESETS,
        "variants": {name: asdict(variant) for name, variant in CONTEXT_KERNEL_VARIANTS.items()},
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str), encoding="utf-8")
    print(f"Writing isolated context-aware run to {out_dir}", flush=True)
    print(f"Device={device}; soft_device={soft_device}", flush=True)

    for dataset_name in args.datasets:
        preset = SMALL3_PRESETS[dataset_name]
        dataset = TUDataset(root=str(args.data_root), name=dataset_name)
        selected = np.arange(len(dataset), dtype=int)
        labels = np.asarray([int(dataset[int(i)].y.item()) for i in selected], dtype=int)
        node_label_mask = set(int(item) for item in preset["mask"])
        node_label_mask_name = "mask_" + "_".join(str(item) for item in sorted(node_label_mask)) if node_label_mask else "none"
        wl_node_label_mask = node_label_mask if args.node_label_mask_scope in {"both", "wl"} else set()
        gin_node_label_mask = node_label_mask if args.node_label_mask_scope in {"both", "gin"} else set()
        train_args = make_train_args(args, preset, node_label_mask_name)
        wl_graphs = [build_labeled_graph(dataset[int(i)], node_label_mask=wl_node_label_mask) for i in selected]
        wl_stats, wl_stat_names, wl_stat_summaries = structural_stats(wl_graphs)
        print(
            f"{dataset_name}: precomputing WL features h1={preset['h1']}, h2={preset['h2']}",
            flush=True,
        )
        wl_features_by_order = {
            1: wl1_features(wl_graphs, int(preset["h1"])),
            2: wl2_features(wl_graphs, int(preset["h2"])),
        }
        data_list, in_dim, edge_dim = preprocess_data_list(
            dataset,
            selected,
            dataset_name=dataset_name,
            model_type=preset["model"],
            degree_cap=args.degree_cap,
            feature_policy=args.feature_policy,
            node_label_mask=gin_node_label_mask,
        )

        print(
            f"{dataset_name}: graphs={len(dataset)}, model={preset['model']}, h=({preset['h1']},{preset['h2']}), "
            f"mask={sorted(node_label_mask)}",
            flush=True,
        )
        for variant_name in args.variants:
            kernel_variant = CONTEXT_KERNEL_VARIANTS[variant_name]
            try:
                variant_dir = out_dir / safe_name(dataset_name) / variant_name
                variant_dir.mkdir(parents=True, exist_ok=True)
                wl_bundle = build_context_wl_bundle(
                    dataset=dataset,
                    selected=selected,
                    labels=labels,
                    dataset_name=dataset_name,
                    preset=preset,
                    kernel_variant=kernel_variant,
                    node_label_mask=wl_node_label_mask,
                    graphs=wl_graphs,
                    stats=wl_stats,
                    stat_names=wl_stat_names,
                    stat_summaries=wl_stat_summaries,
                    features_by_order=wl_features_by_order,
                    args=args,
                    soft_device=soft_device,
                    out_prefix=variant_dir / "wl_context",
                )
                record = train_variant(
                    dataset_name=dataset_name,
                    data_list=data_list,
                    labels=labels,
                    model_type=preset["model"],
                    in_dim=in_dim,
                    edge_dim=edge_dim,
                    num_classes=int(dataset.num_classes),
                    wl_bundle=wl_bundle,
                    use_contrastive=True,
                    args=train_args,
                    out_dir=variant_dir,
                    device=device,
                )
                row = asdict(record)
                row.update(
                    {
                        "kernel_variant": variant_name,
                        "h1": int(preset["h1"]),
                        "h2": int(preset["h2"]),
                        "node_label_mask_values": json.dumps(sorted(int(item) for item in node_label_mask)),
                        "preset_note": preset["note"],
                    }
                )
                rows.append(row)
                write_csv(out_dir / "context_aware_results.partial.csv", rows)
                (out_dir / "context_aware_results.partial.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
                write_csv(out_dir / "context_aware_summary.partial.csv", summarize(rows))
                print(
                    f"{dataset_name}/{variant_name}: test={record.test_acc_mean:.4f} +/- {record.test_acc_std:.4f}",
                    flush=True,
                )
            except Exception as exc:
                failure = {"dataset": dataset_name, "kernel_variant": variant_name, "message": str(exc)}
                failures.append(failure)
                print(f"{dataset_name}/{variant_name}: FAILED: {exc}", flush=True)

    if not rows:
        raise RuntimeError(f"no successful context-aware runs; failures={failures}")
    summary_rows = summarize(rows)
    write_csv(out_dir / "context_aware_results.csv", rows)
    write_csv(out_dir / "context_aware_summary.csv", summary_rows)
    (out_dir / "context_aware_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out_dir / "context_aware_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    if failures:
        (out_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    report = write_report(out_dir, args, rows, summary_rows, failures)
    print(f"Saved context-aware results to {out_dir / 'context_aware_results.csv'}", flush=True)
    print(f"Saved context-aware summary to {out_dir / 'context_aware_summary.csv'}", flush=True)
    print(f"Saved report to {report}", flush=True)


if __name__ == "__main__":
    main()
