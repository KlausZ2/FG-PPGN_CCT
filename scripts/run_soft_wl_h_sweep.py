#!/usr/bin/env python3
"""Sweep Soft 1-WL/2-WL iteration combinations for WLCL only."""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch_geometric.datasets import TUDataset

from train_gin_gine_wl_node_labels import (
    compute_class_scalers,
    compute_hard_threshold,
    estimate_3wl_work,
    graph_nodes,
    graph_size,
    build_labeled_graph,
    label_distribution,
    pair_feature_bundle,
    preprocess_data_list,
    resolve_soft_wl_device,
    safe_name,
    seed_everything,
    soft_wl_kernel_from_features,
    structural_stats,
    train_variant,
    wl3_features,
    wl3_h0_features,
)
from run_recent_gnn_datasets import analyze_kernel, compress_one
from run_recent_gnn_datasets import kernel_from_features


DATASETS = ["MUTAG", "PTC_MR", "ENZYMES", "IMDB-BINARY", "BZR", "COX2", "DHFR"]


def wl1_feature_series(graphs: list[dict], max_h: int) -> dict[int, list[dict[tuple[int, int], int]]]:
    mapping = {}
    colors = []
    features = []
    for graph in graphs:
        labels = graph["labels"]
        graph_colors = {v: compress_one(labels[v], mapping) for v in graph_nodes(graph)}
        colors.append(graph_colors)
        feature = Counter()
        for color, count in Counter(graph_colors.values()).items():
            feature[(0, color)] += count
        features.append(feature)

    series: dict[int, list[dict[tuple[int, int], int]]] = {}
    for t in range(1, max_h + 1):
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
        series[t] = [dict(feature) for feature in features]
    return series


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


def wl2_feature_series(graphs: list[dict], max_h: int) -> dict[int, list[dict[tuple[int, int], int]]]:
    colors = initial_wl2_colors(graphs)
    features = []
    for graph_colors in colors:
        feature = Counter()
        for color, count in Counter(graph_colors.values()).items():
            feature[(0, color)] += count
        features.append(feature)

    series: dict[int, list[dict[tuple[int, int], int]]] = {}
    for t in range(1, max_h + 1):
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
        series[t] = [dict(feature) for feature in features]
    return series


def make_train_args(args: argparse.Namespace, node_label_mask_name: str, wl_mask_name: str, gin_mask_name: str) -> SimpleNamespace:
    return SimpleNamespace(
        affinity_dropout=args.affinity_dropout,
        affinity_hidden_dim=args.affinity_hidden_dim,
        affinity_mode="fixed",
        affinity_supervision_weight=0.0,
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
        wl_node_label_mask_name=wl_mask_name,
        gin_node_label_mask_name=gin_mask_name,
        num_layers=args.num_layers,
        pooling=args.pooling,
        projection_dim=args.projection_dim,
        save_models=False,
        seed=args.seed,
        splits=args.splits,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        weight_decay=args.weight_decay,
        wl_tau=args.wl_tau,
    )


def build_wl_bundle(
    *,
    kernels: list[np.ndarray],
    kernel_names: list[str],
    orders: list[int],
    labels: np.ndarray,
    stats: np.ndarray,
    stat_names: list[str],
    hard_quantile: float,
    kernel_pair_masks: list[np.ndarray] | None,
    npz_path: Path,
    metadata_path: Path,
    metadata: dict,
) -> dict:
    informative_scores, class_scalers = compute_class_scalers(
        kernels,
        labels,
        kernel_pair_masks=kernel_pair_masks,
    )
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

    save_dict = {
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
    }
    for order, kernel in zip(orders, kernels):
        save_dict[f"Knorm_{order}wl"] = kernel
    if kernel_pair_masks is not None:
        save_dict["kernel_pair_masks"] = np.stack(kernel_pair_masks, axis=0).astype(bool)
    np.savez_compressed(npz_path, **save_dict)
    metadata = dict(metadata)
    metadata.update(
        {
            "npz": str(npz_path),
            "hard_thresholds": hard_thresholds.tolist(),
            "class_scalers": class_scalers.tolist(),
            "pair_feature_names": pair_feature_names,
            "kernel_pair_masks_saved": kernel_pair_masks is not None,
        }
    )
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {
        "kernels": kernels,
        "orders": orders,
        "kernel_names": kernel_names,
        "informative_scores": informative_scores,
        "class_scalers": class_scalers,
        "class_weights": class_scalers,
        "hard_thresholds": hard_thresholds,
        "kernel_pair_masks": kernel_pair_masks,
        "pair_features": pair_features,
        "pair_features_raw": pair_features_raw,
        "pair_feature_names": pair_feature_names,
        "npz": npz_path,
        "metadata": metadata_path,
    }


def summarize(records: list[dict], datasets: list[str] | None = None) -> list[dict]:
    summaries = []
    dataset_order = datasets or sorted({row["dataset"] for row in records})
    for dataset in dataset_order:
        rows = [row for row in records if row["dataset"] == dataset]
        if not rows:
            continue
        scores = np.asarray([row["test_acc_mean"] for row in rows], dtype=float)
        best = max(rows, key=lambda item: (item["test_acc_mean"], -item["test_acc_std"]))
        summaries.append(
            {
                "dataset": dataset,
                "runs": len(rows),
                "median_test_acc": float(np.median(scores)),
                "mean_test_acc": float(np.mean(scores)),
                "best_h1": int(best["h1"]),
                "best_h2": int(best["h2"]),
                "best_h3": int(best.get("h3", 0)),
                "best_test_acc_mean": float(best["test_acc_mean"]),
                "best_test_acc_std": float(best["test_acc_std"]),
            }
        )
    return summaries


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_report(out_dir: Path, args: argparse.Namespace, records: list[dict], summaries: list[dict]) -> Path:
    report_path = out_dir / "WL_H_SWEEP_REPORT.md"
    lines = [
        "# WL h Sweep Report",
        "",
        f"- Datasets: {', '.join(args.datasets)}",
        f"- h1 values: {args.min_h}..{args.max_h}",
        f"- h2 values: {args.min_h}..{args.max_h}",
        f"- h3 value: {args.h3}" if 3 in args.wl_orders else "- h3 value: not used",
        f"- Runs per dataset: {(args.max_h - args.min_h + 1) ** 2}",
        f"- Epochs/folds: {args.epochs}/{args.cv_folds}",
        f"- WL match mode: {args.wl_match_mode}",
        f"- Node label mask: {args.node_label_mask_name}",
        f"- Node label mask scope: {args.node_label_mask_scope}",
        f"- Soft WL dim/alpha/epochs/samples/negatives/init: {args.soft_wl_dim}/{args.soft_wl_alpha}/{args.soft_wl_epochs}/{args.soft_wl_samples_per_graph}/{args.soft_wl_negatives}/{args.soft_wl_init_mode}",
        "",
        "## Summary",
        "",
        "| Dataset | Runs | Median Test | Mean Test | Best h1 | Best h2 | Best h3 | Best Test |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["dataset"],
                    str(row["runs"]),
                    f"{row['median_test_acc']:.4f}",
                    f"{row['mean_test_acc']:.4f}",
                    str(row["best_h1"]),
                    str(row["best_h2"]),
                    str(row.get("best_h3", "")),
                    f"{row['best_test_acc_mean']:.4f} +/- {row['best_test_acc_std']:.4f}",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Per-Combination Results",
            "",
            "| Dataset | h1 | h2 | h3 | Test Acc | Val Acc | Seconds |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in sorted(records, key=lambda item: (item["dataset"], item["h1"], item["h2"])):
        lines.append(
            f"| {row['dataset']} | {row['h1']} | {row['h2']} | {row.get('h3', '')} | "
            f"{row['test_acc_mean']:.4f} +/- {row['test_acc_std']:.4f} | "
            f"{row['val_acc_mean']:.4f} +/- {row['val_acc_std']:.4f} | "
            f"{row['train_seconds']:.1f} |"
        )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--data-root", type=Path, default=Path("data/TUDataset"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/gin_gine_wl"))
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--min-h", type=int, default=1)
    parser.add_argument("--max-h", type=int, default=7)
    parser.add_argument("--wl-orders", nargs="*", type=int, default=[1, 2])
    parser.add_argument("--h3", type=int, default=1)
    parser.add_argument("--max-3wl-nodes", type=int, default=49)
    parser.add_argument("--max-3wl-work", type=int, default=0)
    parser.add_argument("--partial-3wl-node-threshold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-protocol", choices=["nested", "paper"], default="nested")
    parser.add_argument("--splits", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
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
    parser.add_argument("--degree-cap", type=int, default=100)
    parser.add_argument("--feature-policy", choices=["auto", "gin-paper", "degree", "constant", "provided"], default="gin-paper")
    parser.add_argument("--node-label-mask", nargs="*", type=int, default=[])
    parser.add_argument("--node-label-mask-name", type=str, default="")
    parser.add_argument("--node-label-mask-scope", choices=["both", "wl", "gin"], default="both")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--wl-match-mode", choices=["soft", "hard"], default="soft")
    parser.add_argument("--soft-wl-dim", type=int, default=128)
    parser.add_argument("--soft-wl-alpha", type=float, default=1.0)
    parser.add_argument("--soft-wl-epochs", type=int, default=5)
    parser.add_argument("--soft-wl-samples-per-graph", type=int, default=64)
    parser.add_argument("--soft-wl-negatives", type=int, default=5)
    parser.add_argument("--soft-wl-batch-size", type=int, default=65536)
    parser.add_argument("--soft-wl-lr", type=float, default=0.01)
    parser.add_argument("--soft-wl-temperature", type=float, default=1.0)
    parser.add_argument("--soft-wl-weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--soft-wl-device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--soft-wl-init-mode", choices=["normal", "equal", "simplex", "orthogonal"], default="normal")
    parser.add_argument("--contrastive-weight", type=float, default=0.1)
    parser.add_argument("--contrastive-tau", type=float, default=0.2)
    parser.add_argument("--wl-tau", type=float, default=0.2)
    parser.add_argument("--hard-quantile", type=float, default=0.9)
    parser.add_argument("--hard-logit-boost", type=float, default=1.0)
    parser.add_argument("--hard-margin", type=float, default=0.0)
    parser.add_argument("--hard-margin-weight", type=float, default=1.0)
    parser.add_argument("--affinity-hidden-dim", type=int, default=32)
    parser.add_argument("--affinity-dropout", type=float, default=0.1)
    parser.add_argument("--no-cuda", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.datasets = list(args.datasets)
    args.wl_orders = sorted(dict.fromkeys(int(order) for order in args.wl_orders))
    unsupported = [order for order in args.wl_orders if order not in {1, 2, 3}]
    if unsupported:
        raise ValueError(f"unsupported WL orders: {unsupported}")
    if 1 not in args.wl_orders or 2 not in args.wl_orders:
        raise ValueError("h sweep expects WL orders 1 and 2 so h1/h2 can be searched")
    node_label_mask = set(int(item) for item in args.node_label_mask)
    if args.node_label_mask_name:
        args.node_label_mask_name = args.node_label_mask_name
    elif node_label_mask:
        args.node_label_mask_name = "mask_" + "_".join(str(item) for item in sorted(node_label_mask))
    else:
        args.node_label_mask_name = "none"
    wl_node_label_mask = node_label_mask if args.node_label_mask_scope in {"both", "wl"} else set()
    gin_node_label_mask = node_label_mask if args.node_label_mask_scope in {"both", "gin"} else set()
    wl_node_label_mask_name = args.node_label_mask_name if wl_node_label_mask else "none"
    gin_node_label_mask_name = args.node_label_mask_name if gin_node_label_mask else "none"
    run_name = args.run_name or time.strftime("soft_wl_h_sweep_%Y%m%d_%H%M%S")
    out_dir = args.results_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    soft_device = resolve_soft_wl_device(args.soft_wl_device, args.no_cuda)
    train_args = make_train_args(args, args.node_label_mask_name, wl_node_label_mask_name, gin_node_label_mask_name)

    all_records: list[dict] = []
    cache_records: list[dict] = []
    for dataset_name in args.datasets:
        print(f"{dataset_name}: loading dataset", flush=True)
        dataset = TUDataset(root=str(args.data_root), name=dataset_name)
        labels = np.asarray([int(dataset[i].y.item()) for i in range(len(dataset))], dtype=int)
        selected = np.arange(len(dataset), dtype=int)
        graphs = [build_labeled_graph(dataset[int(i)], node_label_mask=wl_node_label_mask) for i in selected]
        stats, stat_names, _ = structural_stats(graphs)
        data_list, in_dim, edge_dim = preprocess_data_list(
            dataset,
            selected,
            dataset_name=dataset_name,
            model_type="gin",
            degree_cap=args.degree_cap,
            feature_policy=args.feature_policy,
            node_label_mask=gin_node_label_mask,
        )

        print(f"{dataset_name}: computing WL feature series h={args.min_h}..{args.max_h}", flush=True)
        wl1_series = wl1_feature_series(graphs, args.max_h)
        wl2_series = wl2_feature_series(graphs, args.max_h)

        kernels_1: dict[int, np.ndarray] = {}
        kernels_2: dict[int, np.ndarray] = {}
        fixed_order_kernels: dict[int, np.ndarray] = {}
        fixed_order_names: dict[int, str] = {}
        fixed_order_pair_masks: dict[int, np.ndarray] = {}
        analyses: dict[str, dict] = {}
        soft_metadata: dict[str, dict] = {}
        for h in range(args.min_h, args.max_h + 1):
            for order, series, target in [(1, wl1_series, kernels_1), (2, wl2_series, kernels_2)]:
                start = time.time()
                print(f"{dataset_name}: {args.wl_match_mode} {order}-WL h={h}", flush=True)
                if args.wl_match_mode == "soft":
                    _, norm_kernel, info = soft_wl_kernel_from_features(
                        series[h],
                        dim=args.soft_wl_dim,
                        alpha=args.soft_wl_alpha,
                        epochs=args.soft_wl_epochs,
                        samples_per_graph=args.soft_wl_samples_per_graph,
                        negative_samples=args.soft_wl_negatives,
                        batch_size=args.soft_wl_batch_size,
                        lr=args.soft_wl_lr,
                        temperature=args.soft_wl_temperature,
                        weight_decay=args.soft_wl_weight_decay,
                        seed=args.seed + order * 1009 + h * 9173,
                        device=soft_device,
                        init_mode=args.soft_wl_init_mode,
                    )
                else:
                    _, norm_kernel = kernel_from_features(series[h])
                    info = {
                        "num_colors": len({key for feature in series[h] for key in feature}),
                        "match_threshold_tau": math.nan,
                        "random_dot_mean": math.nan,
                        "random_dot_std": math.nan,
                        "positive_pairs_sampled": 0,
                    }
                target[h] = norm_kernel
                kernel_prefix = "Soft" if args.wl_match_mode == "soft" else "Hard"
                kernel_name = f"{kernel_prefix} {order}-WL h={h}"
                analyses[kernel_name] = analyze_kernel(norm_kernel, labels, kernel_name)
                info["total_seconds"] = float(time.time() - start)
                soft_metadata[f"{order}-wl-h{h}"] = info
                cache_records.append(
                    {
                        "dataset": dataset_name,
                        "order": order,
                        "h": h,
                        "num_colors": int(info["num_colors"]),
                        "match_threshold_tau": float(info["match_threshold_tau"]),
                        "random_dot_mean": float(info["random_dot_mean"]),
                        "random_dot_std": float(info["random_dot_std"]),
                        "positive_pairs_sampled": int(info["positive_pairs_sampled"]),
                        "seconds": float(info["total_seconds"]),
                    }
                )

        if 3 in args.wl_orders:
            start = time.time()
            graph_sizes = np.asarray([graph_size(graph) for graph in graphs], dtype=np.int64)
            if args.partial_3wl_node_threshold > 0:
                eligible = np.where(graph_sizes < int(args.partial_3wl_node_threshold))[0].astype(int)
                three_graphs = [graphs[int(idx)] for idx in eligible]
                pair_mask = np.zeros((len(graphs), len(graphs)), dtype=bool)
                if eligible.size:
                    pair_mask[np.ix_(eligible, eligible)] = True
            else:
                eligible = np.arange(len(graphs), dtype=int)
                three_graphs = graphs
                pair_mask = np.ones((len(graphs), len(graphs)), dtype=bool)
                max_nodes = int(np.max(graph_sizes)) if graph_sizes.size else 0
                if args.h3 > 0 and max_nodes > args.max_3wl_nodes:
                    raise RuntimeError(
                        f"3-WL requested but selected max_nodes={max_nodes} exceeds --max-3wl-nodes={args.max_3wl_nodes}"
                    )
            if args.max_3wl_work > 0 and args.h3 > 0:
                work = estimate_3wl_work(graph_sizes[eligible])
                if work > args.max_3wl_work:
                    raise RuntimeError(
                        f"3-WL h={args.h3} estimated sum(n^4)={work} exceeds --max-3wl-work={args.max_3wl_work}"
                    )
            print(
                f"{dataset_name}: {args.wl_match_mode} 3-WL h={args.h3} "
                f"eligible={len(three_graphs)}/{len(graphs)}",
                flush=True,
            )
            if three_graphs:
                features_3 = wl3_h0_features(three_graphs) if args.h3 == 0 else wl3_features(three_graphs, args.h3)
                if args.wl_match_mode == "soft":
                    _, small_kernel, info = soft_wl_kernel_from_features(
                        features_3,
                        dim=args.soft_wl_dim,
                        alpha=args.soft_wl_alpha,
                        epochs=args.soft_wl_epochs,
                        samples_per_graph=args.soft_wl_samples_per_graph,
                        negative_samples=args.soft_wl_negatives,
                        batch_size=args.soft_wl_batch_size,
                        lr=args.soft_wl_lr,
                        temperature=args.soft_wl_temperature,
                        weight_decay=args.soft_wl_weight_decay,
                        seed=args.seed + 3 * 1009 + args.h3 * 9173,
                        device=soft_device,
                        init_mode=args.soft_wl_init_mode,
                    )
                else:
                    _, small_kernel = kernel_from_features(features_3)
                    info = {
                        "num_colors": len({key for feature in features_3 for key in feature}),
                        "match_threshold_tau": math.nan,
                        "random_dot_mean": math.nan,
                        "random_dot_std": math.nan,
                        "positive_pairs_sampled": 0,
                    }
                kernel_3 = np.zeros((len(graphs), len(graphs)), dtype=np.float32)
                kernel_3[np.ix_(eligible, eligible)] = small_kernel
            else:
                kernel_3 = np.zeros((len(graphs), len(graphs)), dtype=np.float32)
                info = {
                    "num_colors": 0,
                    "match_threshold_tau": math.nan,
                    "random_dot_mean": math.nan,
                    "random_dot_std": math.nan,
                    "positive_pairs_sampled": 0,
                }
            info["total_seconds"] = float(time.time() - start)
            info["partial_3wl"] = bool(args.partial_3wl_node_threshold > 0)
            info["eligible_graphs"] = int(len(three_graphs))
            info["node_threshold"] = int(args.partial_3wl_node_threshold)
            kernel_prefix = "Soft" if args.wl_match_mode == "soft" else "Hard"
            kernel_name_3 = (
                f"{kernel_prefix} 3-WL(<{args.partial_3wl_node_threshold} nodes) h={args.h3}"
                if args.partial_3wl_node_threshold > 0
                else f"{kernel_prefix} 3-WL h={args.h3}"
            )
            fixed_order_kernels[3] = kernel_3
            fixed_order_names[3] = kernel_name_3
            fixed_order_pair_masks[3] = pair_mask
            analyses[kernel_name_3] = analyze_kernel(kernel_3, labels, kernel_name_3)
            soft_metadata[f"3-wl-h{args.h3}"] = info
            cache_records.append(
                {
                    "dataset": dataset_name,
                    "order": 3,
                    "h": args.h3,
                    "num_colors": int(info["num_colors"]),
                    "match_threshold_tau": float(info["match_threshold_tau"]),
                    "random_dot_mean": float(info["random_dot_mean"]),
                    "random_dot_std": float(info["random_dot_std"]),
                    "positive_pairs_sampled": int(info["positive_pairs_sampled"]),
                    "seconds": float(info["total_seconds"]),
                }
            )

        dataset_dir = out_dir / safe_name(dataset_name)
        dataset_dir.mkdir(parents=True, exist_ok=True)
        for h1 in range(args.min_h, args.max_h + 1):
            for h2 in range(args.min_h, args.max_h + 1):
                combo_name = f"h1_{h1}_h2_{h2}"
                combo_dir = dataset_dir / combo_name
                combo_dir.mkdir(parents=True, exist_ok=True)
                metadata = {
                    "dataset": dataset_name,
                    "label_distribution": label_distribution(labels),
                    "h": {"1": h1, "2": h2, "3": args.h3 if 3 in args.wl_orders else None},
                    "orders": args.wl_orders,
                    "kernel_names": [],
                    "wl_match_mode": args.wl_match_mode,
                    "node_label_mask": sorted(int(item) for item in node_label_mask),
                    "node_label_mask_name": args.node_label_mask_name,
                    "node_label_mask_scope": args.node_label_mask_scope,
                    "wl_node_label_mask": sorted(int(item) for item in wl_node_label_mask),
                    "gin_node_label_mask": sorted(int(item) for item in gin_node_label_mask),
                    "soft_wl": soft_metadata,
                    "analyses": {},
                }
                combo_orders: list[int] = []
                combo_kernels: list[np.ndarray] = []
                combo_names: list[str] = []
                combo_masks: list[np.ndarray] = []
                for order in args.wl_orders:
                    if order == 1:
                        name = f"{'Soft' if args.wl_match_mode == 'soft' else 'Hard'} 1-WL h={h1}"
                        kernel = kernels_1[h1]
                        mask = np.ones_like(kernel, dtype=bool)
                    elif order == 2:
                        name = f"{'Soft' if args.wl_match_mode == 'soft' else 'Hard'} 2-WL h={h2}"
                        kernel = kernels_2[h2]
                        mask = np.ones_like(kernel, dtype=bool)
                    elif order == 3:
                        name = fixed_order_names[3]
                        kernel = fixed_order_kernels[3]
                        mask = fixed_order_pair_masks[3]
                    else:
                        raise ValueError(f"unsupported WL order: {order}")
                    combo_orders.append(order)
                    combo_kernels.append(kernel)
                    combo_names.append(name)
                    combo_masks.append(mask)
                    metadata["analyses"][name] = analyses.get(name, analyze_kernel(kernel, labels, name))
                metadata["kernel_names"] = combo_names
                wl_bundle = build_wl_bundle(
                    kernels=combo_kernels,
                    kernel_names=combo_names,
                    orders=combo_orders,
                    labels=labels,
                    stats=stats,
                    stat_names=stat_names,
                    hard_quantile=args.hard_quantile,
                    kernel_pair_masks=combo_masks,
                    npz_path=combo_dir / "wl_combo.npz",
                    metadata_path=combo_dir / "wl_combo.json",
                    metadata=metadata,
                )
                print(f"{dataset_name}: training WLCL h1={h1}, h2={h2}", flush=True)
                record = train_variant(
                    dataset_name=dataset_name,
                    data_list=data_list,
                    labels=labels,
                    model_type="gin",
                    in_dim=in_dim,
                    edge_dim=edge_dim,
                    num_classes=int(dataset.num_classes),
                    wl_bundle=wl_bundle,
                    use_contrastive=True,
                    args=train_args,
                    out_dir=combo_dir,
                    device=device,
                )
                row = asdict(record)
                row.update({"h1": h1, "h2": h2, "h3": args.h3 if 3 in args.wl_orders else 0})
                all_records.append(row)
                write_csv(out_dir / "sweep_results.partial.csv", all_records)
                write_csv(out_dir / "kernel_cache.partial.csv", cache_records)
                summaries = summarize(all_records, args.datasets)
                write_csv(out_dir / "sweep_summary.partial.csv", summaries)
                (out_dir / "sweep_results.partial.json").write_text(json.dumps(all_records, indent=2), encoding="utf-8")

    summaries = summarize(all_records, args.datasets)
    write_csv(out_dir / "sweep_results.csv", all_records)
    write_csv(out_dir / "kernel_cache.csv", cache_records)
    write_csv(out_dir / "sweep_summary.csv", summaries)
    (out_dir / "sweep_results.json").write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    report = write_report(out_dir, args, all_records, summaries)
    print(f"Saved sweep results to {out_dir / 'sweep_results.csv'}")
    print(f"Saved sweep summary to {out_dir / 'sweep_summary.csv'}")
    print(f"Saved report to {report}")


if __name__ == "__main__":
    main()
