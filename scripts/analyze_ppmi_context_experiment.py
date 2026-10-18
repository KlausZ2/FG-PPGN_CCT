#!/usr/bin/env python3
"""Create class-level PPMI-pair and performance diagnostics.

Pair diagnostics are computed independently for the full dataset and for each
class.  ``PPMI > 0`` follows the exact event definition used by
``run_ppmi_context_aware_gnn.py``.  Statistical significance uses a one-sided
Fisher/hypergeometric graph-presence test for positive association, followed
by Benjamini-Hochberg correction at FDR 0.05 within each
dataset/class/feature-bank family.

The performance comparison consumes out-of-fold prediction CSVs from a
controlled historical co-occurrence arm and a PPMI arm and reports per-class
precision, recall, F1, and paired correctness changes.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, triu
from scipy.stats import hypergeom
from torch_geometric.datasets import TUDataset


ROOT = Path(__file__).resolve().parents[1]
CONTEXT_DIR = ROOT / "context_aware_wl"
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(CONTEXT_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

from run_context_aware_gnn_search import (  # noqa: E402
    build_labeled_graph,
    parse_mask,
    read_best_gnn_configs,
    wl1_features,
    wl2_features,
)
from run_ppmi_context_aware_gnn import (  # noqa: E402
    build_ppmi_statistics,
    ppmi_for_pairs,
)
from train_gin_gine_wl_node_labels import index_wl_feature_counts  # noqa: E402


DEFAULT_DATASETS = [
    "MUTAG",
    "PTC_MR",
    "ENZYMES",
    "IMDB-BINARY",
    "COX2",
    "PROTEINS",
    "NCI1",
]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def benjamini_hochberg_significant(p_values: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Return the BH step-up rejection mask."""
    values = np.asarray(p_values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("p_values must be one-dimensional")
    if not 0 < q < 1:
        raise ValueError("q must be in (0, 1)")
    if values.size == 0:
        return np.zeros(0, dtype=bool)
    if np.any(~np.isfinite(values)) or np.any(values < 0) or np.any(values > 1):
        raise ValueError("p_values must be finite values in [0, 1]")

    order = np.argsort(values, kind="mergesort")
    ordered = values[order]
    thresholds = q * np.arange(1, values.size + 1, dtype=np.float64) / values.size
    passed = np.flatnonzero(ordered <= thresholds)
    rejected = np.zeros(values.size, dtype=bool)
    if passed.size:
        cutoff = ordered[int(passed[-1])]
        rejected = values <= cutoff
    return rejected


def _binary_presence_matrix(
    graph_ids: list[np.ndarray],
    *,
    num_colors: int,
) -> csr_matrix:
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    for graph_idx, ids in enumerate(graph_ids):
        unique_ids = np.unique(np.asarray(ids, dtype=np.int64))
        if unique_ids.size:
            rows.append(np.full(unique_ids.size, graph_idx, dtype=np.int64))
            cols.append(unique_ids)
    if not rows:
        return csr_matrix((len(graph_ids), num_colors), dtype=np.int32)
    row_idx = np.concatenate(rows)
    col_idx = np.concatenate(cols)
    data = np.ones(row_idx.size, dtype=np.int32)
    return csr_matrix(
        (data, (row_idx, col_idx)),
        shape=(len(graph_ids), num_colors),
        dtype=np.int32,
    )


def summarize_pair_family(
    graph_ids: list[np.ndarray],
    graph_weights: list[np.ndarray],
    *,
    num_colors: int,
    dataset: str,
    class_label: str,
    feature_bank: str,
    fdr: float,
    thresholds: list[float] | None = None,
) -> dict:
    """Summarize all supported unordered pairs for one graph subset."""
    graph_count = len(graph_ids)
    presence = _binary_presence_matrix(graph_ids, num_colors=num_colors)
    document_frequency = np.asarray(presence.sum(axis=0)).reshape(-1).astype(np.int64)
    active_colors = np.flatnonzero(document_frequency > 0)
    possible_pairs = int(active_colors.size * (active_colors.size - 1) // 2)

    # Multiplication enumerates only pairs that share at least one graph.  The
    # strict upper triangle makes every unordered pair appear exactly once.
    cooccurrence = triu(presence.T @ presence, k=1, format="coo")
    left = cooccurrence.row.astype(np.int64, copy=False)
    right = cooccurrence.col.astype(np.int64, copy=False)
    both = cooccurrence.data.astype(np.int64, copy=False)
    observed_pairs = int(left.size)

    statistics = build_ppmi_statistics(
        graph_ids,
        graph_weights,
        num_colors=num_colors,
    )
    ppmi = ppmi_for_pairs(statistics, left, right)
    positive = ppmi > 0

    if observed_pairs:
        # For binary graph presence, Fisher's one-sided positive-association
        # p-value is the upper tail of the corresponding hypergeometric law.
        p_values = hypergeom.sf(
            both - 1,
            graph_count,
            document_frequency[left],
            document_frequency[right],
        )
        significant = benjamini_hochberg_significant(p_values, q=fdr)
    else:
        significant = np.zeros(0, dtype=bool)
    significant_positive = significant & positive

    positive_count = int(np.sum(positive))
    significant_count = int(np.sum(significant_positive))
    row = {
        "dataset": dataset,
        "class_label": class_label,
        "feature_bank": feature_bank,
        "graphs": int(graph_count),
        "active_colors": int(active_colors.size),
        "all_possible_distinct_pairs": possible_pairs,
        "observed_cooccur_pairs": observed_pairs,
        "ppmi_nonzero_pairs": positive_count,
        "ppmi_significant_nonzero_pairs": significant_count,
        "observed_pair_fraction_of_all": (
            float(observed_pairs / possible_pairs) if possible_pairs else 0.0
        ),
        "ppmi_nonzero_fraction_of_all": (
            float(positive_count / possible_pairs) if possible_pairs else 0.0
        ),
        "ppmi_nonzero_fraction_of_observed": (
            float(positive_count / observed_pairs) if observed_pairs else 0.0
        ),
        "ppmi_significant_fraction_of_all": (
            float(significant_count / possible_pairs) if possible_pairs else 0.0
        ),
        "ppmi_significant_fraction_of_observed": (
            float(significant_count / observed_pairs) if observed_pairs else 0.0
        ),
        "ppmi_significant_fraction_of_nonzero": (
            float(significant_count / positive_count) if positive_count else 0.0
        ),
        "positive_ppmi_mean": float(ppmi[positive].mean()) if positive_count else 0.0,
        "positive_ppmi_median": float(np.median(ppmi[positive])) if positive_count else 0.0,
        "positive_ppmi_max": float(ppmi[positive].max()) if positive_count else 0.0,
        "significance_test": "one-sided Fisher exact graph-presence association",
        "multiple_testing": f"Benjamini-Hochberg FDR={fdr:g} within this row/family",
    }
    for threshold in sorted(set(thresholds or [])):
        if threshold <= 0:
            continue
        key = str(float(threshold)).replace(".", "p")
        above = ppmi > threshold
        significant_above = significant & above
        above_count = int(np.sum(above))
        significant_above_count = int(np.sum(significant_above))
        row[f"ppmi_gt_{key}_pairs"] = above_count
        row[f"ppmi_gt_{key}_fraction_of_all"] = (
            float(above_count / possible_pairs) if possible_pairs else 0.0
        )
        row[f"ppmi_gt_{key}_fraction_of_observed"] = (
            float(above_count / observed_pairs) if observed_pairs else 0.0
        )
        row[f"significant_ppmi_gt_{key}_pairs"] = significant_above_count
        row[f"significant_ppmi_gt_{key}_fraction_of_all"] = (
            float(significant_above_count / possible_pairs) if possible_pairs else 0.0
        )
        row[f"significant_ppmi_gt_{key}_fraction_of_observed"] = (
            float(significant_above_count / observed_pairs) if observed_pairs else 0.0
        )
    return row


def compute_pair_diagnostics(
    *,
    datasets: list[str],
    data_root: Path,
    best_config_csv: Path,
    fdr: float,
    thresholds: list[float] | None = None,
    checkpoint_path: Path | None = None,
    jobs: int = 1,
) -> list[dict]:
    """Compute exact pair diagnostics, parallelizing independent datasets."""
    existing_rows: list[dict] = []
    if checkpoint_path is not None:
        checkpoint_json = checkpoint_path.with_suffix(".json")
        if checkpoint_json.exists():
            loaded = json.loads(checkpoint_json.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing_rows = [row for row in loaded if row.get("dataset") in datasets]

    existing_keys = {
        (str(row["dataset"]), str(row["feature_bank"]), str(row["class_label"]))
        for row in existing_rows
    }
    worker_args = [
        (
            dataset_name,
            data_root,
            best_config_csv,
            fdr,
            thresholds,
            {key for key in existing_keys if key[0] == dataset_name},
        )
        for dataset_name in datasets
        if not _dataset_pair_rows_complete(existing_rows, dataset_name)
    ]

    rows = list(existing_rows)
    if jobs <= 1:
        results = map(_compute_dataset_pair_diagnostics, worker_args)
        for dataset_rows in results:
            rows.extend(dataset_rows)
            _write_pair_checkpoint(checkpoint_path, rows)
    elif worker_args:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(jobs, len(worker_args))
        ) as executor:
            futures = {
                executor.submit(_compute_dataset_pair_diagnostics, item): item[0]
                for item in worker_args
            }
            for future in concurrent.futures.as_completed(futures):
                dataset_name = futures[future]
                dataset_rows = future.result()
                rows.extend(dataset_rows)
                _write_pair_checkpoint(checkpoint_path, rows)
                print(
                    f"{dataset_name}: exact pair diagnostics complete "
                    f"({len(dataset_rows)} new rows)",
                    flush=True,
                )

    dataset_order = {name: index for index, name in enumerate(datasets)}
    rows.sort(key=lambda row: _pair_row_sort_key(row, dataset_order))
    _write_pair_checkpoint(checkpoint_path, rows)
    return rows


def _dataset_pair_rows_complete(rows: list[dict], dataset: str) -> bool:
    """Recognize a fully checkpointed dataset without rebuilding its WL banks."""
    bank_classes: dict[str, set[str]] = {}
    for row in rows:
        if str(row.get("dataset")) != dataset:
            continue
        bank_classes.setdefault(str(row["feature_bank"]), set()).add(
            str(row["class_label"])
        )
    if len(bank_classes) != 2:
        return False
    class_sets = list(bank_classes.values())
    return "ALL" in class_sets[0] and class_sets[0] == class_sets[1]


def _pair_row_sort_key(row: dict, dataset_order: dict[str, int]) -> tuple:
    class_label = str(row["class_label"])
    class_key = -1 if class_label == "ALL" else int(class_label)
    bank_name = str(row["feature_bank"])
    bank_key = 0 if bank_name.startswith("WL1(") else 1
    return (dataset_order[str(row["dataset"])], bank_key, class_key)


def _write_pair_checkpoint(checkpoint_path: Path | None, rows: list[dict]) -> None:
    if checkpoint_path is None:
        return
    write_csv(checkpoint_path, rows)
    checkpoint_path.with_suffix(".json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )


def _compute_dataset_pair_diagnostics(args: tuple) -> list[dict]:
    (
        dataset_name,
        data_root,
        best_config_csv,
        fdr,
        thresholds,
        existing_keys,
    ) = args
    configs = read_best_gnn_configs(best_config_csv)
    rows: list[dict] = []
    if dataset_name not in configs:
        raise RuntimeError(f"missing {dataset_name} in {best_config_csv}")
    config = configs[dataset_name]
    dataset = TUDataset(root=str(data_root), name=dataset_name)
    labels = np.asarray([int(data.y.item()) for data in dataset], dtype=np.int64)
    mask = set(config.mask)
    graphs = [build_labeled_graph(data, node_label_mask=mask) for data in dataset]
    feature_banks = {
        f"WL1(h={config.h1})": wl1_features(graphs, config.h1),
        f"WL2(h={config.h2},{config.wl2_pair_mode})": wl2_features(
            graphs,
            config.h2,
            pair_mode=config.wl2_pair_mode,
        ),
    }

    for bank_name, features in feature_banks.items():
        graph_ids, graph_weights, total_counts, _ = index_wl_feature_counts(features)
        subsets = [("ALL", np.arange(len(graph_ids), dtype=np.int64))]
        subsets.extend(
            (str(int(label)), np.flatnonzero(labels == label))
            for label in np.unique(labels)
        )
        for class_label, indices in subsets:
            key = (dataset_name, bank_name, class_label)
            if key in existing_keys:
                continue
            selected_ids = [graph_ids[int(i)] for i in indices]
            selected_weights = [graph_weights[int(i)] for i in indices]
            row = summarize_pair_family(
                selected_ids,
                selected_weights,
                num_colors=int(total_counts.size),
                dataset=dataset_name,
                class_label=class_label,
                feature_bank=bank_name,
                fdr=fdr,
                thresholds=thresholds,
            )
            rows.append(row)
            print(
                f"{dataset_name}/{bank_name}/class={class_label}: "
                f"PPMI>0 {row['ppmi_nonzero_pairs']}/{row['observed_cooccur_pairs']}; "
                f"significant {row['ppmi_significant_nonzero_pairs']}",
                flush=True,
            )
    return rows


def read_prediction_csv(path: Path) -> dict[int, tuple[int, int]]:
    rows: dict[int, tuple[int, int]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            graph_id = int(row["graph_id"])
            rows[graph_id] = (int(row["true_label"]), int(row["predicted_label"]))
    return rows


def prediction_path_from_run(run_dir: Path, dataset: str) -> Path:
    rows_path = run_dir / "context_aware_gnn_rows.json"
    if not rows_path.exists():
        raise FileNotFoundError(rows_path)
    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    matches = [row for row in rows if str(row["dataset"]).upper() == dataset.upper()]
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one result row for {dataset} in {rows_path}; got {len(matches)}"
        )
    path = Path(matches[0]["oof_predictions"])
    if not path.exists():
        # Allow run directories to be moved after training.
        candidates = list(run_dir.glob(f"**/{dataset.lower().replace('-', '_')}*_oof.csv"))
        if len(candidates) != 1:
            raise FileNotFoundError(path)
        path = candidates[0]
    return path


def _binary_class_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    label: int,
) -> dict[str, float | int]:
    true_positive = int(np.sum((truth == label) & (prediction == label)))
    false_positive = int(np.sum((truth != label) & (prediction == label)))
    false_negative = int(np.sum((truth == label) & (prediction != label)))
    support = int(np.sum(truth == label))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / support if support else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "support": support,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def compare_predictions(
    *,
    dataset: str,
    cooccur_path: Path,
    ppmi_path: Path,
) -> list[dict]:
    cooccur = read_prediction_csv(cooccur_path)
    ppmi = read_prediction_csv(ppmi_path)
    if set(cooccur) != set(ppmi):
        raise RuntimeError(f"OOF graph IDs differ for {dataset}")
    graph_ids = np.asarray(sorted(cooccur), dtype=np.int64)
    co_truth = np.asarray([cooccur[int(i)][0] for i in graph_ids], dtype=np.int64)
    ppmi_truth = np.asarray([ppmi[int(i)][0] for i in graph_ids], dtype=np.int64)
    if not np.array_equal(co_truth, ppmi_truth):
        raise RuntimeError(f"OOF true labels differ for {dataset}")
    co_pred = np.asarray([cooccur[int(i)][1] for i in graph_ids], dtype=np.int64)
    ppmi_pred = np.asarray([ppmi[int(i)][1] for i in graph_ids], dtype=np.int64)

    rows: list[dict] = []
    classes = np.unique(co_truth)
    for label in classes:
        co_metrics = _binary_class_metrics(co_truth, co_pred, int(label))
        ppmi_metrics = _binary_class_metrics(co_truth, ppmi_pred, int(label))
        class_mask = co_truth == label
        co_correct = co_pred == co_truth
        ppmi_correct = ppmi_pred == co_truth
        rows.append(
            {
                "dataset": dataset,
                "class_label": str(int(label)),
                "support": int(np.sum(class_mask)),
                "cooccur_precision": co_metrics["precision"],
                "ppmi_precision": ppmi_metrics["precision"],
                "delta_precision": float(ppmi_metrics["precision"] - co_metrics["precision"]),
                "cooccur_recall": co_metrics["recall"],
                "ppmi_recall": ppmi_metrics["recall"],
                "delta_recall": float(ppmi_metrics["recall"] - co_metrics["recall"]),
                "cooccur_f1": co_metrics["f1"],
                "ppmi_f1": ppmi_metrics["f1"],
                "delta_f1": float(ppmi_metrics["f1"] - co_metrics["f1"]),
                "cooccur_correct": int(np.sum(class_mask & co_correct)),
                "ppmi_correct": int(np.sum(class_mask & ppmi_correct)),
                "gained_correct": int(np.sum(class_mask & ~co_correct & ppmi_correct)),
                "lost_correct": int(np.sum(class_mask & co_correct & ~ppmi_correct)),
                "net_correct": int(np.sum(class_mask & ppmi_correct) - np.sum(class_mask & co_correct)),
            }
        )

    co_accuracy = float(np.mean(co_pred == co_truth))
    ppmi_accuracy = float(np.mean(ppmi_pred == co_truth))
    rows.append(
        {
            "dataset": dataset,
            "class_label": "ALL",
            "support": int(co_truth.size),
            "cooccur_precision": float(np.mean([row["cooccur_precision"] for row in rows])),
            "ppmi_precision": float(np.mean([row["ppmi_precision"] for row in rows])),
            "delta_precision": float(np.mean([row["delta_precision"] for row in rows])),
            "cooccur_recall": float(np.mean([row["cooccur_recall"] for row in rows])),
            "ppmi_recall": float(np.mean([row["ppmi_recall"] for row in rows])),
            "delta_recall": float(np.mean([row["delta_recall"] for row in rows])),
            "cooccur_f1": float(np.mean([row["cooccur_f1"] for row in rows])),
            "ppmi_f1": float(np.mean([row["ppmi_f1"] for row in rows])),
            "delta_f1": float(np.mean([row["delta_f1"] for row in rows])),
            "cooccur_accuracy": co_accuracy,
            "ppmi_accuracy": ppmi_accuracy,
            "delta_accuracy": ppmi_accuracy - co_accuracy,
            "cooccur_correct": int(np.sum(co_pred == co_truth)),
            "ppmi_correct": int(np.sum(ppmi_pred == co_truth)),
            "gained_correct": int(np.sum((co_pred != co_truth) & (ppmi_pred == co_truth))),
            "lost_correct": int(np.sum((co_pred == co_truth) & (ppmi_pred != co_truth))),
            "net_correct": int(np.sum(ppmi_pred == co_truth) - np.sum(co_pred == co_truth)),
        }
    )
    return rows


def _format_run_template(template: str, dataset: str) -> Path:
    slug = dataset.lower().replace("-", "_")
    return Path(template.format(dataset=dataset, slug=slug))


def write_report(
    path: Path,
    pair_rows: list[dict],
    performance_rows: list[dict],
    *,
    fdr: float,
) -> None:
    lines = [
        "# PPMI Context-Aware GNN Diagnostics",
        "",
        "## Definitions",
        "",
        "- `PPMI nonzero`: exact class-local PPMI is greater than zero.",
        "- `Significant nonzero`: PPMI is positive and the graph-presence association passes a one-sided Fisher/hypergeometric test with "
        f"Benjamini-Hochberg FDR {fdr:g} correction within the dataset/class/feature-bank family.",
        "- Pair proportions are reported against both all possible distinct pairs and actually observed co-occurring pairs in the CSV.",
        "- Performance uses paired out-of-fold predictions from identical graph IDs and reports PPMI minus historical co-occurrence.",
    ]
    if performance_rows:
        lines.extend(
            [
                "",
                "## Overall Performance",
                "",
                "| Dataset | Cooccur Acc | PPMI Acc | Delta | Cooccur Macro-F1 | PPMI Macro-F1 | Delta | Gained/Lost |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in performance_rows:
            if row["class_label"] != "ALL":
                continue
            lines.append(
                f"| {row['dataset']} | {row['cooccur_accuracy']:.4f} | {row['ppmi_accuracy']:.4f} | "
                f"{row['delta_accuracy']:+.4f} | {row['cooccur_f1']:.4f} | {row['ppmi_f1']:.4f} | "
                f"{row['delta_f1']:+.4f} | {row['gained_correct']}/{row['lost_correct']} |"
            )
        lines.extend(
            [
                "",
                "## Class-level performance changes",
                "",
                "| Dataset | Class | Support | Delta precision | Delta recall | Delta F1 | Gained/Lost | Net correct |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in performance_rows:
            if row["class_label"] == "ALL":
                continue
            lines.append(
                f"| {row['dataset']} | {row['class_label']} | {row['support']} | "
                f"{row['delta_precision']:+.4f} | {row['delta_recall']:+.4f} | "
                f"{row['delta_f1']:+.4f} | {row['gained_correct']}/{row['lost_correct']} | "
                f"{row['net_correct']:+d} |"
            )
        lines.extend(
            [
                "",
                "The full per-class precision, recall, F1, and paired correctness counts are in `ppmi_class_performance.csv`.",
            ]
        )

    lines.extend(
        [
            "",
            "## Pair Summary",
            "",
            "| Dataset | Class | Bank | PPMI>0 / observed | Significant / observed | PPMI>0 / all | Significant / all |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for row in pair_rows:
        lines.append(
            f"| {row['dataset']} | {row['class_label']} | {row['feature_bank']} | "
            f"{row['ppmi_nonzero_fraction_of_observed']:.4f} | "
            f"{row['ppmi_significant_fraction_of_observed']:.4f} | "
            f"{row['ppmi_nonzero_fraction_of_all']:.6f} | "
            f"{row['ppmi_significant_fraction_of_all']:.6f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/TUDataset")
    parser.add_argument(
        "--best-config-csv",
        type=Path,
        default=ROOT / "configs/ppmi_gin_learned_all7.csv",
    )
    parser.add_argument("--fdr", type=float, default=0.05)
    parser.add_argument(
        "--ppmi-thresholds",
        nargs="*",
        type=float,
        default=[0.0, 0.5, 1.0, 2.0],
        help="Also record class-level pair proportions above these PPMI thresholds.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--cooccur-run-template",
        type=str,
        default="",
        help="Format string with {dataset} or {slug}, pointing to each control run directory.",
    )
    parser.add_argument(
        "--ppmi-run-template",
        type=str,
        default="",
        help="Format string with {dataset} or {slug}, pointing to each PPMI run directory.",
    )
    parser.add_argument(
        "--skip-pair-diagnostics",
        action="store_true",
        help="Only compare OOF predictions.",
    )
    parser.add_argument(
        "--pair-jobs",
        type=int,
        default=1,
        help="Datasets to analyze concurrently (exact pair enumeration per dataset).",
    )
    args = parser.parse_args()
    args.datasets = [name.upper() for name in args.datasets]
    if bool(args.cooccur_run_template) != bool(args.ppmi_run_template):
        raise ValueError("provide both run templates or neither")
    if not 0 < args.fdr < 1:
        raise ValueError("--fdr must be in (0, 1)")
    if any(value < 0 for value in args.ppmi_thresholds):
        raise ValueError("--ppmi-thresholds must be non-negative")
    if args.pair_jobs < 1:
        raise ValueError("--pair-jobs must be positive")
    return args


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pair_rows = []
    if not args.skip_pair_diagnostics:
        pair_rows = compute_pair_diagnostics(
            datasets=args.datasets,
            data_root=args.data_root,
            best_config_csv=args.best_config_csv,
            fdr=args.fdr,
            thresholds=args.ppmi_thresholds,
            checkpoint_path=args.out_dir / "ppmi_pair_proportions_by_class.partial.csv",
            jobs=args.pair_jobs,
        )
        write_csv(args.out_dir / "ppmi_pair_proportions_by_class.csv", pair_rows)
        (args.out_dir / "ppmi_pair_proportions_by_class.json").write_text(
            json.dumps(pair_rows, indent=2), encoding="utf-8"
        )

    performance_rows: list[dict] = []
    if args.cooccur_run_template:
        for dataset in args.datasets:
            control_dir = _format_run_template(args.cooccur_run_template, dataset)
            ppmi_dir = _format_run_template(args.ppmi_run_template, dataset)
            performance_rows.extend(
                compare_predictions(
                    dataset=dataset,
                    cooccur_path=prediction_path_from_run(control_dir, dataset),
                    ppmi_path=prediction_path_from_run(ppmi_dir, dataset),
                )
            )
        write_csv(args.out_dir / "ppmi_class_performance.csv", performance_rows)
        (args.out_dir / "ppmi_class_performance.json").write_text(
            json.dumps(performance_rows, indent=2), encoding="utf-8"
        )

    write_report(
        args.out_dir / "PPMI_CONTEXT_EXPERIMENT_RESULTS.md",
        pair_rows,
        performance_rows,
        fdr=args.fdr,
    )


if __name__ == "__main__":
    main()
