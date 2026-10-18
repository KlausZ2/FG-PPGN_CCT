#!/usr/bin/env python3
"""Cluster context-aware WL color tokens before constructing GNN guidance kernels.

The original context-aware kernel collapses every token in a graph into one
weighted sum.  This runner keeps the token construction unchanged, fits a
global weighted KMeans per WL order, builds one weighted subgraph embedding per
graph/cluster, and compares several ways of matching those subgraph embeddings.

It intentionally lives beside, rather than inside, the earlier GNN runner so
the original experiments and their artifacts remain reproducible.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import silhouette_score
from torch_geometric.datasets import TUDataset

from run_context_aware_gnn_search import (
    DEFAULT_DATASETS,
    build_bundle_from_kernels,
    make_train_args,
    mask_name,
    normalize_kernel,
    preprocess_data_list,
    read_best_gnn_configs,
    select_candidate_configs,
)
from run_context_aware_mlp_search import (
    ContextTokenOrder,
    all_tokens_matrix,
    context_tokens_from_features,
    fit_global_cluster,
)
from run_context_aware_small3 import (
    CONTEXT_KERNEL_VARIANTS,
    safe_name,
    stable_offset,
    write_csv,
)
from train_gin_gine_wl_node_labels import (
    build_labeled_graph,
    graph_size,
    label_distribution,
    resolve_soft_wl_device,
    seed_everything,
    structural_stats,
    train_variant,
    wl1_features,
    wl2_features,
)


ROOT = Path(__file__).resolve().parents[1]
CONTEXT_DIR = ROOT / "context_aware_wl"


def unit_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, np.maximum(norms, 1.0e-12), out=np.zeros_like(x), where=norms > 1.0e-12)


def direct_sum_kernel(bundle: ContextTokenOrder) -> np.ndarray:
    rows = []
    for tokens, weights in zip(bundle.tokens, bundle.weights):
        if tokens.size == 0 or float(weights.sum()) <= 0:
            rows.append(np.zeros((int(bundle.metadata["dim"]),), dtype=np.float32))
        else:
            rows.append((weights[:, None] * tokens).sum(axis=0).astype(np.float32))
    graph_repr = unit_rows(np.vstack(rows))
    return normalize_kernel((graph_repr @ graph_repr.T + 1.0) * 0.5)


def sampled_silhouette(tokens: np.ndarray, weights: np.ndarray, labels: np.ndarray, seed: int) -> float:
    if tokens.shape[0] < 10 or np.unique(labels).size < 2:
        return math.nan
    rng = np.random.default_rng(seed)
    sample_n = min(3000, tokens.shape[0])
    if sample_n < tokens.shape[0]:
        probs = weights.astype(np.float64)
        probs = probs / probs.sum() if probs.sum() > 0 else None
        sample = rng.choice(tokens.shape[0], size=sample_n, replace=False, p=probs)
    else:
        sample = np.arange(tokens.shape[0])
    if np.unique(labels[sample]).size < 2:
        return math.nan
    try:
        return float(silhouette_score(tokens[sample], labels[sample], metric="cosine"))
    except Exception:
        return math.nan


def cluster_subgraphs(
    bundle: ContextTokenOrder,
    *,
    k: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    tokens_all, weights_all, _ = all_tokens_matrix(bundle)
    model = fit_global_cluster(tokens_all, weights_all, k, seed)
    if model is None:
        labels_all = np.zeros((tokens_all.shape[0],), dtype=np.int64)
        centers = np.zeros((1, int(bundle.metadata["dim"])), dtype=np.float32)
    else:
        labels_all = model.predict(tokens_all).astype(np.int64)
        centers = np.asarray(model.cluster_centers_, dtype=np.float32)

    num_graphs = len(bundle.tokens)
    dim = int(bundle.metadata["dim"])
    subgraphs = np.zeros((num_graphs, k, dim), dtype=np.float32)
    masses = np.zeros((num_graphs, k), dtype=np.float32)
    offset = 0
    for graph_idx, (tokens, weights) in enumerate(zip(bundle.tokens, bundle.weights)):
        graph_labels = labels_all[offset : offset + tokens.shape[0]]
        offset += tokens.shape[0]
        for cluster_id in range(min(k, centers.shape[0])):
            selected = graph_labels == cluster_id
            if not np.any(selected):
                continue
            subgraphs[graph_idx, cluster_id] = (weights[selected, None] * tokens[selected]).sum(axis=0)
            masses[graph_idx, cluster_id] = float(weights[selected].sum())
    subgraphs = unit_rows(subgraphs)
    raw_masses = masses.copy()
    mass_totals = masses.sum(axis=1, keepdims=True)
    masses = np.divide(masses, np.maximum(mass_totals, 1.0e-12), out=np.zeros_like(masses), where=mass_totals > 1.0e-12)

    active_counts = (masses > 1.0e-10).sum(axis=1)
    entropy = np.zeros((num_graphs,), dtype=np.float64)
    for graph_idx, row in enumerate(masses):
        positive = row[row > 1.0e-12]
        if positive.size > 1:
            entropy[graph_idx] = float(-(positive * np.log(positive)).sum() / math.log(k))
    global_mean = np.average(tokens_all, axis=0, weights=weights_all) if weights_all.sum() > 0 else tokens_all.mean(axis=0)
    total_sse = float(np.sum(weights_all[:, None] * (tokens_all - global_mean) ** 2))
    within_sse = float(getattr(model, "inertia_", total_sse)) if model is not None else total_sse
    explained = 1.0 - within_sse / max(total_sse, 1.0e-12)
    center_unit = unit_rows(centers)
    center_cos = center_unit @ center_unit.T
    off_diag = center_cos[~np.eye(center_cos.shape[0], dtype=bool)] if center_cos.shape[0] > 1 else np.asarray([])
    silhouette = sampled_silhouette(tokens_all, weights_all, labels_all, seed)
    mean_active = float(np.mean(active_counts))
    mean_entropy = float(np.mean(entropy))
    heterogeneous = bool(
        centers.shape[0] >= 2
        and mean_active >= 1.5
        and explained >= 0.15
        and math.isfinite(silhouette)
        and silhouette >= 0.05
    )
    diagnostics = {
        "requested_k": int(k),
        "actual_k": int(centers.shape[0]),
        "num_token_samples": int(tokens_all.shape[0]),
        "silhouette_cosine_sample": silhouette,
        "weighted_explained_dispersion": float(explained),
        "mean_graph_active_clusters": mean_active,
        "median_graph_active_clusters": float(np.median(active_counts)),
        "mean_graph_cluster_entropy": mean_entropy,
        "mean_graph_dominant_mass": float(np.mean(np.max(masses, axis=1))),
        "mean_centroid_cosine_offdiag": float(np.mean(off_diag)) if off_diag.size else math.nan,
        "max_centroid_cosine_offdiag": float(np.max(off_diag)) if off_diag.size else math.nan,
        "heterogeneous_by_preregistered_rule": heterogeneous,
        "heterogeneity_rule": "active>=1.5 and explained>=0.15 and cosine silhouette>=0.05",
        "raw_mass_mean": float(np.mean(raw_masses.sum(axis=1))),
    }
    return subgraphs, masses, diagnostics


def aligned_kernel(subgraphs: np.ndarray, masses: np.ndarray, method: str) -> np.ndarray:
    n, k, _ = subgraphs.shape
    out = np.zeros((n, n), dtype=np.float32)
    overlap = np.zeros((n, n), dtype=np.float32)
    for cluster_id in range(k):
        raw_cos = np.clip(subgraphs[:, cluster_id] @ subgraphs[:, cluster_id].T, -1.0, 1.0)
        if method == "rbf05":
            semantic = np.exp(-(1.0 - raw_cos) / 0.5).astype(np.float32)
            coeff = np.sqrt(masses[:, cluster_id, None] * masses[None, :, cluster_id])
        else:
            semantic = ((raw_cos + 1.0) * 0.5).astype(np.float32)
            if method == "bhatt":
                coeff = np.sqrt(masses[:, cluster_id, None] * masses[None, :, cluster_id])
            elif method in {"min", "overlap"}:
                coeff = np.minimum(masses[:, cluster_id, None], masses[None, :, cluster_id])
            else:
                raise ValueError(f"unknown aligned method: {method}")
        out += coeff * semantic
        overlap += coeff
    if method == "overlap":
        semantic_mean = np.divide(out, np.maximum(overlap, 1.0e-12), out=np.zeros_like(out), where=overlap > 1.0e-12)
        out = semantic_mean * np.sqrt(np.clip(overlap, 0.0, 1.0))
    return normalize_kernel(out)


def chamfer_kernel(subgraphs: np.ndarray, masses: np.ndarray, block_size: int = 64) -> np.ndarray:
    """Symmetric mass-weighted best-subgraph matching without slot alignment."""
    n, k, dim = subgraphs.shape
    flat_target = subgraphs.reshape(n * k, dim)
    active_target = (masses > 1.0e-12)[None, :, None, :]
    directed = np.zeros((n, n), dtype=np.float32)
    for start in range(0, n, block_size):
        stop = min(n, start + block_size)
        source = subgraphs[start:stop]
        raw = source.reshape((stop - start) * k, dim) @ flat_target.T
        sims = ((np.clip(raw, -1.0, 1.0) + 1.0) * 0.5).reshape(stop - start, k, n, k).transpose(0, 2, 1, 3)
        sims = np.where(active_target, sims, -1.0)
        best = np.maximum(sims.max(axis=-1), 0.0)
        directed[start:stop] = (best * masses[start:stop, None, :]).sum(axis=-1)
    return normalize_kernel((directed + directed.T) * 0.5)


def build_cluster_kernels(
    order_bundles: dict[int, ContextTokenOrder],
    *,
    ks: list[int],
    methods: list[str],
    direct_blends: list[float],
    seed: int,
) -> tuple[dict[str, list[np.ndarray]], dict]:
    direct = {order: direct_sum_kernel(bundle) for order, bundle in order_bundles.items()}
    kernels: dict[str, list[np.ndarray]] = {"direct": [direct[order] for order in sorted(direct)]}
    metadata: dict = {"direct": {"description": "original all-token weighted sum"}, "clusterings": {}}
    for k in ks:
        per_order = {}
        for order, bundle in order_bundles.items():
            subgraphs, masses, diagnostics = cluster_subgraphs(
                bundle,
                k=k,
                seed=seed + order * 1009 + k * 7919,
            )
            per_order[order] = {"subgraphs": subgraphs, "masses": masses, "diagnostics": diagnostics}
            metadata["clusterings"][f"order{order}_k{k}"] = diagnostics
        for method in methods:
            clustered_by_order = {}
            for order in sorted(per_order):
                item = per_order[order]
                if method == "chamfer":
                    clustered = chamfer_kernel(item["subgraphs"], item["masses"])
                else:
                    clustered = aligned_kernel(item["subgraphs"], item["masses"], method)
                clustered_by_order[order] = clustered
            for direct_blend in direct_blends:
                name = f"k{k}_{method}_d{int(round(100 * direct_blend)):02d}"
                kernels[name] = [
                    normalize_kernel((1.0 - direct_blend) * clustered_by_order[order] + direct_blend * direct[order])
                    for order in sorted(clustered_by_order)
                ]
                metadata[name] = {
                    "k": int(k),
                    "similarity": method,
                    "direct_sum_blend": float(direct_blend),
                    "description": "cluster subgraph kernel optionally blended with the original direct-sum kernel",
                }
    return kernels, metadata


def build_order_bundles(dataset, selected: np.ndarray, config, args, soft_device: torch.device):
    wl_mask = set(config.mask) if args.node_label_mask_scope in {"both", "wl"} else set()
    graphs = [build_labeled_graph(dataset[int(i)], node_label_mask=wl_mask) for i in selected]
    features = {1: wl1_features(graphs, config.h1), 2: wl2_features(graphs, config.h2)}
    variant = CONTEXT_KERNEL_VARIANTS[config.variant]
    bundles = {}
    for order in (1, 2):
        h = config.h1 if order == 1 else config.h2
        bundles[order] = context_tokens_from_features(
            features[order],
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
            seed=args.seed + stable_offset(config.variant) + h * (1009 if order == 1 else 2029),
            device=soft_device,
            init_mode=args.soft_wl_init_mode,
        )
    return graphs, bundles


def row_from_record(record, *, best, config, scheme: str, scheme_info: dict, phase: str) -> dict:
    row = asdict(record)
    row.update(
        {
            "phase": phase,
            "scheme": scheme,
            "cluster_k": int(scheme_info.get("k", 0)),
            "similarity": scheme_info.get("similarity", "direct_sum"),
            "direct_sum_blend": float(scheme_info.get("direct_sum_blend", 1.0 if scheme == "direct" else 0.0)),
            "context_variant": config.variant,
            "h1": int(config.h1),
            "h2": int(config.h2),
            "mask": json.dumps(list(config.mask)),
            "original_best_model": best.best_model,
            "original_best_fusion": best.fusion,
            "original_best_mean": math.nan,
            "hidden_dim": int(best.hidden_dim),
            "num_layers": int(best.num_layers),
            "dropout": float(best.dropout),
        }
    )
    return row


def run_dataset(dataset_name: str, args, out_dir: Path) -> tuple[list[dict], list[dict]]:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    soft_device = resolve_soft_wl_device(args.soft_wl_device, args.no_cuda)
    best = read_best_gnn_configs(args.best_gnn_config_csv)[dataset_name]
    # Keep the backbone fixed to the previously selected best context-aware
    # GNN for this dataset; only the guidance kernel changes in this runner.
    args.hidden_dim = int(best.hidden_dim)
    args.num_layers = int(best.num_layers)
    args.dropout = float(best.dropout)
    candidates = select_candidate_configs(dataset_name, args)
    if not candidates:
        raise RuntimeError(f"no context config for {dataset_name}")
    config = candidates[0]
    dataset = TUDataset(root=str(args.data_root), name=dataset_name)
    selected = np.arange(len(dataset), dtype=int)
    labels = np.asarray([int(dataset[int(i)].y.item()) for i in selected], dtype=int)
    dataset_dir = out_dir / safe_name(dataset_name)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    start = time.time()
    graphs, order_bundles = build_order_bundles(dataset, selected, config, args, soft_device)
    kernel_map, kernel_metadata = build_cluster_kernels(
        order_bundles,
        ks=args.cluster_k,
        methods=args.similarities,
        direct_blends=args.direct_blends,
        seed=args.seed + stable_offset(dataset_name),
    )
    if args.schemes:
        requested = set(args.schemes)
        missing = sorted(requested - set(kernel_map))
        if missing:
            raise ValueError(f"unknown requested schemes {missing}; generated={sorted(kernel_map)}")
        kernel_map = {name: value for name, value in kernel_map.items() if name in requested}
    metadata_path = dataset_dir / "cluster_kernel_metadata.json"
    metadata_path.write_text(json.dumps(kernel_metadata, indent=2, default=str), encoding="utf-8")
    print(
        f"{dataset_name}: tokens+kernels ready in {time.time() - start:.1f}s; schemes={list(kernel_map)}; "
        f"device={device}; labels={label_distribution(labels)}",
        flush=True,
    )
    if args.diagnostics_only:
        return [], []

    gin_mask = set(config.mask) if args.node_label_mask_scope in {"both", "gin"} else set()
    data_list, in_dim, edge_dim = preprocess_data_list(
        dataset,
        selected,
        dataset_name=dataset_name,
        model_type=best.best_model,
        degree_cap=args.degree_cap,
        feature_policy=args.feature_policy,
        node_label_mask=gin_mask,
    )
    stats, stat_names, stat_summaries = structural_stats(graphs)
    graph_sizes = np.asarray([graph_size(graph) for graph in graphs], dtype=np.int64)
    rows = []
    failures = []
    affinity_mode = "learned" if best.fusion in {"ca_learned", "ca_fused_learned"} else "fixed"
    train_args = make_train_args(
        args,
        affinity_mode=affinity_mode,
        node_label_mask_name=mask_name(config.mask),
        learn_order_scalars=best.fusion == "ca_sep",
    )
    for scheme, kernels in kernel_map.items():
        try:
            scheme_dir = dataset_dir / scheme
            scheme_dir.mkdir(parents=True, exist_ok=True)
            bundle = build_bundle_from_kernels(
                dataset_name=dataset_name,
                selected=selected,
                labels=labels,
                stats=stats,
                stat_names=stat_names,
                stat_summaries=stat_summaries,
                graph_sizes=graph_sizes,
                config=config,
                fusion=f"cluster_{scheme}",
                kernels=kernels,
                raw_kernels=kernels,
                kernel_names=[f"{scheme} 1-WL", f"{scheme} 2-WL"],
                args=args,
                out_prefix=scheme_dir / "wl_clustered_context_gnn",
            )
            record = train_variant(
                dataset_name=dataset_name,
                data_list=data_list,
                labels=labels,
                model_type=best.best_model,
                in_dim=in_dim,
                edge_dim=edge_dim,
                num_classes=int(dataset.num_classes),
                wl_bundle=bundle,
                use_contrastive=True,
                args=train_args,
                out_dir=scheme_dir,
                device=device,
            )
            record.total_graphs = len(dataset)
            row = row_from_record(
                record,
                best=best,
                config=config,
                scheme=scheme,
                scheme_info=kernel_metadata[scheme],
                phase=args.phase,
            )
            rows.append(row)
            write_csv(dataset_dir / "clustered_context_gnn_rows.partial.csv", rows)
            print(f"{dataset_name}/{scheme}: {record.test_acc_mean:.4f} +/- {record.test_acc_std:.4f}", flush=True)
        except Exception as exc:
            failure = {"dataset": dataset_name, "scheme": scheme, "message": str(exc)}
            failures.append(failure)
            print(f"{dataset_name}/{scheme}: FAILED {exc}", flush=True)
    if rows:
        write_csv(dataset_dir / "clustered_context_gnn_rows.csv", rows)
        (dataset_dir / "clustered_context_gnn_rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if failures:
        (dataset_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    return rows, failures


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=DEFAULT_DATASETS)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/TUDataset")
    parser.add_argument("--runs-dir", type=Path, default=CONTEXT_DIR / "runs")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--phase", choices=["screen", "full"], default="screen")
    parser.add_argument("--cluster-k", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--similarities", nargs="+", choices=["bhatt", "min", "overlap", "rbf05", "chamfer"], default=["bhatt", "min", "overlap", "rbf05", "chamfer"])
    parser.add_argument("--direct-blends", nargs="+", type=float, default=[0.0, 0.25])
    parser.add_argument("--schemes", nargs="*", default=[])
    parser.add_argument("--diagnostics-only", action="store_true")
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--cv-folds", type=int, default=2)
    parser.add_argument("--cv-protocol", choices=["nested", "paper"], default="nested")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--projection-dim", type=int, default=64)
    parser.add_argument("--pooling", choices=["auto", "add", "mean"], default="auto")
    parser.add_argument("--sortpool-k", type=int, default=30)
    parser.add_argument("--gat-heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr-decay-step", type=int, default=50)
    parser.add_argument("--lr-decay-gamma", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--degree-cap", type=int, default=100)
    parser.add_argument("--feature-policy", choices=["auto", "gin-paper", "degree", "constant", "provided"], default="gin-paper")
    parser.add_argument("--node-label-mask-scope", choices=["both", "wl", "gin"], default="both")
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
    parser.add_argument("--contrastive-weight", type=float, default=0.1)
    parser.add_argument("--contrastive-tau", type=float, default=0.2)
    parser.add_argument("--wl-tau", type=float, default=0.2)
    parser.add_argument("--hard-quantile", type=float, default=0.9)
    parser.add_argument("--hard-logit-boost", type=float, default=1.0)
    parser.add_argument("--hard-margin", type=float, default=0.0)
    parser.add_argument("--hard-margin-weight", type=float, default=1.0)
    parser.add_argument("--affinity-hidden-dim", type=int, default=32)
    parser.add_argument("--affinity-dropout", type=float, default=0.1)
    parser.add_argument("--affinity-supervision-weight", type=float, default=0.1)
    parser.add_argument("--no-cuda", action="store_true")
    args = parser.parse_args()
    args.datasets = [name.upper() for name in args.datasets]
    args.similarities = [name.lower() for name in args.similarities]
    if any(k < 2 for k in args.cluster_k):
        raise ValueError("all cluster k values must be >=2")
    if any(value < 0 or value >= 1 for value in args.direct_blends):
        raise ValueError("direct blends must be in [0,1)")

    # Fields consumed by the shared best-config resolver and train_args helper.
    args.best_gnn_config_csv = CONTEXT_DIR / "gnn_context_aware_best.csv"
    args.svm_runs_dir = CONTEXT_DIR / "runs"
    args.use_best_gnn_configs = True
    args.top_configs_per_dataset = 2
    args.splits = 1
    args.train_ratio = 0.8
    args.val_ratio = 0.1
    args.save_models = False
    args.negative_schemes = []
    args.negative_noise_std = 0.05
    args.negative_noise_samples = 1
    args.negative_noise_max_ratio = 0.5
    args.random_negative_weight = 0.2
    args.hard_negative_noise_weight = 0.2
    args.dimdrop_negative_weight = 0.2
    args.projected_negative_weight = 0.2
    args.projected_negative_alpha = 0.05
    args.projected_negative_beta = 0.25
    args.projected_negative_semantic_margin = 0.0
    args.dimdrop_top_frac = 0.25
    args.dimdrop_loss_margin = 0.02
    args.independent_noise_multiplier = 3.0
    return args


def main():
    args = parse_args()
    out_dir = args.runs_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    all_rows = []
    all_failures = []
    for dataset_name in args.datasets:
        rows, failures = run_dataset(dataset_name, args, out_dir)
        all_rows.extend(rows)
        all_failures.extend(failures)
        if all_rows:
            write_csv(out_dir / "clustered_context_gnn_rows.partial.csv", all_rows)
    if all_rows:
        write_csv(out_dir / "clustered_context_gnn_rows.csv", all_rows)
        (out_dir / "clustered_context_gnn_rows.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    if all_failures:
        (out_dir / "failures.json").write_text(json.dumps(all_failures, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
