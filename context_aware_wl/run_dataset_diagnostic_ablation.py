#!/usr/bin/env python3
"""Leakage-controlled diagnostic feature ablations for the seven TU datasets.

This is deliberately a small diagnostic, not a competing graph model.  Every
outer fold selects the classifier on its validation fold and evaluates the test
fold once.  All preprocessing is fit on the training portion of that fold.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch_geometric.datasets import TUDataset


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASETS = ["MUTAG", "PTC_MR", "ENZYMES", "IMDB-BINARY", "BZR", "COX2", "DHFR"]


def stratified_rotating_folds(labels: np.ndarray, folds: int, seed: int):
    """Use one test and one validation fold; each graph is tested exactly once."""
    rng = np.random.default_rng(seed)
    by_class = {}
    for label in np.unique(labels):
        indices = np.where(labels == label)[0]
        rng.shuffle(indices)
        by_class[int(label)] = [part.astype(int) for part in np.array_split(indices, folds)]
    result = []
    for fold in range(folds):
        val_fold = (fold + 1) % folds
        test = np.concatenate([parts[fold] for parts in by_class.values()]).astype(int)
        val = np.concatenate([parts[val_fold] for parts in by_class.values()]).astype(int)
        train = np.concatenate(
            [
                np.concatenate([part for part_id, part in enumerate(parts) if part_id not in {fold, val_fold}])
                for parts in by_class.values()
            ]
        ).astype(int)
        result.append((train, val, test))
    return result


def one_hot_hist(values, width: int) -> np.ndarray:
    if values is None or width <= 0:
        return np.zeros((0,), dtype=np.float64)
    array = values.detach().cpu().numpy()
    if array.ndim == 1:
        labels = array.astype(int)
        counts = np.bincount(labels.clip(min=0), minlength=width)[:width].astype(np.float64)
    else:
        counts = array.sum(axis=0).astype(np.float64)
        if counts.size < width:
            counts = np.pad(counts, (0, width - counts.size))
        counts = counts[:width]
    total = counts.sum()
    return counts / total if total > 0 else counts


def graph_features(data, node_width: int, edge_width: int, degree_cap: int):
    n = int(data.num_nodes)
    edges = data.edge_index.detach().cpu().numpy()
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from((int(u), int(v)) for u, v in edges.T if int(u) != int(v))
    m = int(graph.number_of_edges())
    degrees = np.asarray([degree for _, degree in graph.degree()], dtype=np.float64)
    components = int(nx.number_connected_components(graph)) if n else 0
    triangles = float(sum(nx.triangles(graph).values()) / 3.0) if n else 0.0
    density = float(nx.density(graph)) if n > 1 else 0.0
    clustering = float(nx.average_clustering(graph)) if n > 1 else 0.0
    transitivity = float(nx.transitivity(graph)) if n > 2 else 0.0
    structure = np.asarray(
        [
            math.log1p(n),
            math.log1p(m),
            float(degrees.mean()) if degrees.size else 0.0,
            float(degrees.std()) if degrees.size else 0.0,
            float(degrees.max()) if degrees.size else 0.0,
            density,
            math.log1p(components),
            math.log1p(max(0, m - n + components)),
            math.log1p(triangles),
            clustering,
            transitivity,
        ],
        dtype=np.float64,
    )
    degree_labels = np.minimum(degrees.astype(int), degree_cap) if degrees.size else np.zeros((0,), dtype=int)
    degree_hist = np.bincount(degree_labels, minlength=degree_cap + 1).astype(np.float64)
    degree_hist = degree_hist / max(1.0, degree_hist.sum())
    node_hist = one_hot_hist(getattr(data, "x", None), node_width)
    edge_hist = one_hot_hist(getattr(data, "edge_attr", None), edge_width)
    raw_stats = {
        "nodes": n,
        "edges": m,
        "mean_degree": float(degrees.mean()) if degrees.size else 0.0,
        "density": density,
        "components": components,
        "cycle_rank": max(0, m - n + components),
        "triangles": triangles,
        "clustering": clustering,
    }
    return structure, degree_hist, node_hist, edge_hist, raw_stats


def candidate_estimators(seed: int):
    for class_weight in (None, "balanced"):
        for c_value in (0.01, 0.1, 1.0, 10.0):
            name = f"logreg_C{c_value:g}_{class_weight or 'plain'}"
            model = LogisticRegression(
                C=c_value,
                class_weight=class_weight,
                max_iter=5000,
                random_state=seed,
            )
            yield name, model
        for c_value in (1.0, 10.0):
            for gamma in ("scale", 0.1):
                name = f"rbf_C{c_value:g}_g{gamma}_{class_weight or 'plain'}"
                model = SVC(C=c_value, gamma=gamma, kernel="rbf", class_weight=class_weight, random_state=seed)
                yield name, model


def nested_evaluate(X: np.ndarray, y: np.ndarray, folds: int, seed: int):
    fold_rows = []
    for fold, (train, val, test) in enumerate(stratified_rotating_folds(y, folds, seed)):
        best = None
        for model_name, estimator in candidate_estimators(seed + fold):
            model = make_pipeline(StandardScaler(), estimator)
            model.fit(X[train], y[train])
            prediction = model.predict(X[val])
            key = (accuracy_score(y[val], prediction), balanced_accuracy_score(y[val], prediction), model_name)
            if best is None or key > best[0]:
                best = (key, model_name, estimator)
        assert best is not None
        train_val = np.concatenate([train, val])
        final_model = make_pipeline(StandardScaler(), best[2])
        final_model.fit(X[train_val], y[train_val])
        test_prediction = final_model.predict(X[test])
        fold_rows.append(
            {
                "fold": fold,
                "selected_model": best[1],
                "val_acc": float(best[0][0]),
                "test_acc": float(accuracy_score(y[test], test_prediction)),
                "test_balanced_acc": float(balanced_accuracy_score(y[test], test_prediction)),
            }
        )
    tests = np.asarray([row["test_acc"] for row in fold_rows])
    balanced = np.asarray([row["test_balanced_acc"] for row in fold_rows])
    return {
        "test_acc_mean": float(tests.mean()),
        "test_acc_std": float(tests.std()),
        "test_balanced_acc_mean": float(balanced.mean()),
        "folds": fold_rows,
    }


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_stats(dataset_name: str, dataset, labels: np.ndarray, raw_stats: list[dict]):
    rows = []
    for class_id in [None, *sorted(np.unique(labels).tolist())]:
        indices = np.arange(len(labels)) if class_id is None else np.where(labels == class_id)[0]
        record = {
            "dataset": dataset_name,
            "class": "all" if class_id is None else int(class_id),
            "graphs": int(len(indices)),
        }
        for key in raw_stats[0]:
            values = np.asarray([raw_stats[int(index)][key] for index in indices], dtype=float)
            record[f"{key}_mean"] = float(values.mean())
            record[f"{key}_std"] = float(values.std())
            if class_id is None and key in {"nodes", "edges"}:
                record[f"{key}_min"] = float(values.min())
                record[f"{key}_max"] = float(values.max())
        rows.append(record)
    return rows


def render_report(
    path: Path,
    summaries: list[dict],
    stats: list[dict],
    datasets: list[str],
    seed: int,
    folds: int,
):
    by_dataset_stats = {row["dataset"]: row for row in stats if row["class"] == "all"}
    lines = [
        "# Dataset Diagnostic Ablation",
        "",
        "This diagnostic uses only low-order, human-interpretable graph features. In each rotating five-fold split, hyperparameters are selected on validation data, preprocessing is fit on training data, and the held-out test fold is evaluated once.",
        "",
        f"Seed: `{seed}`; folds: `{folds}`.",
        "",
        "## Dataset statistics in the actual PyG inputs",
        "",
        "| Dataset | Graphs/classes | Class counts | Nodes avg [min,max] | Edges avg [min,max] | Mean degree | Density | Components | Cycle rank | Clustering |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in datasets:
        row = by_dataset_stats[dataset]
        class_rows = [item for item in stats if item["dataset"] == dataset and item["class"] != "all"]
        counts = ", ".join(f"{item['class']}:{item['graphs']}" for item in class_rows)
        lines.append(
            f"| {dataset} | {row['graphs']}/{len(class_rows)} | {counts} | "
            f"{row['nodes_mean']:.2f} [{row['nodes_min']:.0f},{row['nodes_max']:.0f}] | "
            f"{row['edges_mean']:.2f} [{row['edges_min']:.0f},{row['edges_max']:.0f}] | "
            f"{row['mean_degree_mean']:.2f} | {row['density_mean']:.3f} | {row['components_mean']:.2f} | "
            f"{row['cycle_rank_mean']:.2f} | {row['clustering_mean']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Nested-CV feature ablation",
            "",
            "`all_simple` concatenates structure, degree histogram, node-label composition, and edge-label composition when present. Values are accuracy mean +/- population std over the five outer folds.",
            "",
            "| Dataset | Majority | Structure | Degree hist | Node-label hist | Edge-label hist | All simple |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for dataset in datasets:
        rows = {row["feature_family"]: row for row in summaries if row["dataset"] == dataset}
        def cell(name):
            if name not in rows:
                return "n/a"
            row = rows[name]
            return f"{row['test_acc_mean']:.4f} +/- {row['test_acc_std']:.4f}"
        lines.append(
            f"| {dataset} | {rows['majority']['test_acc_mean']:.4f} | {cell('structure')} | {cell('degree_hist')} | "
            f"{cell('node_label_hist')} | {cell('edge_label_hist')} | {cell('all_simple')} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "These rows quantify how much signal a low-capacity classifier can extract from coarse statistics. They do not isolate the causal contribution of context-aware WL, and a weak simple baseline does not prove that a high-order model learned the intended motif. Conversely, a strong simple baseline warns that graph size/composition confounding may explain part of a model's score.",
            "",
            "Class-conditional statistics, selected models, and per-fold scores are in the companion CSV/JSON files.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/TUDataset")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "context_aware_wl/dataset_diagnostic_ablation")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument("--degree-cap", type=int, default=10)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    stats_rows = []
    fold_details = []
    for dataset_name in args.datasets:
        dataset = TUDataset(root=str(args.data_root), name=dataset_name)
        labels = np.asarray([int(dataset[index].y.item()) for index in range(len(dataset))], dtype=int)
        node_width = int(dataset.num_features)
        edge_width = int(dataset.num_edge_features)
        blocks = [graph_features(dataset[index], node_width, edge_width, args.degree_cap) for index in range(len(dataset))]
        structure = np.vstack([item[0] for item in blocks])
        degree_hist = np.vstack([item[1] for item in blocks])
        node_hist = np.vstack([item[2] for item in blocks]) if node_width else np.zeros((len(dataset), 0))
        edge_hist = np.vstack([item[3] for item in blocks]) if edge_width else np.zeros((len(dataset), 0))
        raw_stats = [item[4] for item in blocks]
        stats_rows.extend(summarize_stats(dataset_name, dataset, labels, raw_stats))

        counts = np.bincount(labels)
        majority = float(counts.max() / counts.sum())
        summaries.append(
            {
                "dataset": dataset_name,
                "feature_family": "majority",
                "feature_dim": 0,
                "test_acc_mean": majority,
                "test_acc_std": 0.0,
                "test_balanced_acc_mean": 1.0 / max(1, len(counts)),
            }
        )
        families = {
            "structure": structure,
            "degree_hist": degree_hist,
            "node_label_hist": node_hist,
            "edge_label_hist": edge_hist,
            "all_simple": np.concatenate([structure, degree_hist, node_hist, edge_hist], axis=1),
        }
        for family, matrix in families.items():
            if matrix.shape[1] == 0:
                continue
            result = nested_evaluate(matrix, labels, args.folds, args.seed)
            summaries.append(
                {
                    "dataset": dataset_name,
                    "feature_family": family,
                    "feature_dim": int(matrix.shape[1]),
                    "test_acc_mean": result["test_acc_mean"],
                    "test_acc_std": result["test_acc_std"],
                    "test_balanced_acc_mean": result["test_balanced_acc_mean"],
                }
            )
            for row in result["folds"]:
                fold_details.append({"dataset": dataset_name, "feature_family": family, **row})
        print(f"{dataset_name}: completed diagnostic ablations", flush=True)

    write_csv(args.out_dir / "ablation_summary.csv", summaries)
    write_csv(args.out_dir / "dataset_stats_by_class.csv", stats_rows)
    write_csv(args.out_dir / "ablation_folds.csv", fold_details)
    (args.out_dir / "results.json").write_text(
        json.dumps({"summary": summaries, "stats": stats_rows, "folds": fold_details}, indent=2), encoding="utf-8"
    )
    render_report(
        args.out_dir / "DATASET_DIAGNOSTIC_ABLATION.md",
        summaries,
        stats_rows,
        args.datasets,
        args.seed,
        args.folds,
    )


if __name__ == "__main__":
    main()
