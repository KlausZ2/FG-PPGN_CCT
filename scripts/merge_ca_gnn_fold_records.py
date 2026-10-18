#!/usr/bin/env python3
"""Merge independently trained CA-GNN folds into one OOF run record."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "context_aware_wl"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_context_aware_gnn_search as runner  # noqa: E402
from train_gin_gine_wl_node_labels import plot_learning_curves  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-root", type=Path, required=True)
    parser.add_argument("--condition-dir", type=Path, required=True)
    parser.add_argument("--aggregate-run-dir", type=Path)
    parser.add_argument("--expected-folds", type=int, default=5)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_curve(path: Path) -> list[dict[str, float]]:
    return [
        {key: float(value) for key, value in row.items() if value != ""}
        for row in read_csv(path)
    ]


def aggregate_diagnostics(records: list[dict]) -> dict[str, float]:
    diagnostics = [json.loads(record["augmentation_diagnostics"]) for record in records]
    merged: dict[str, float] = {}
    for key in sorted(set().union(*(row.keys() for row in diagnostics))):
        values = [float(row[key]) for row in diagnostics if key in row]
        merged[key] = float(sum(values) if key.endswith("_count") else np.mean(values))
    prefix = "node_add_hard_negative_"
    for name, numerator, denominator in (
        ("candidate_to_selected_ratio", "generated_count", "selected_count"),
        ("acceptance_rate", "selected_count", "eligible_anchor_count"),
        ("pre_alignment_acceptance_rate", "pre_alignment_selected_count", "eligible_anchor_count"),
        ("alignment_retention_rate", "selected_count", "pre_alignment_selected_count"),
        ("positive_alignment_rate", "positive_alignment_count", "pre_alignment_selected_count"),
    ):
        denominator_value = merged.get(prefix + denominator, 0.0)
        merged[prefix + name] = (
            merged.get(prefix + numerator, 0.0) / denominator_value
            if denominator_value > 0.0
            else 0.0
        )
    return merged


def merge_folds(args: argparse.Namespace) -> dict:
    record_paths = [
        args.fold_root / f"fold{fold + 1}" / "record.json"
        for fold in range(args.expected_folds)
    ]
    missing = [path for path in record_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing fold records: {missing}")
    records = [json.loads(path.read_text(encoding="utf-8")) for path in record_paths]
    datasets = {record["dataset"] for record in records}
    if len(datasets) != 1:
        raise ValueError(f"fold records contain multiple datasets: {datasets}")
    dataset = next(iter(datasets))
    invariant_keys = (
        "model",
        "fusion",
        "variant",
        "context_variant",
        "h1",
        "h2",
        "mask",
        "wl2_pair_mode",
        "epochs",
    )
    for key in invariant_keys:
        values = {json.dumps(record[key], sort_keys=True) for record in records}
        if len(values) != 1:
            raise ValueError(f"fold mismatch for {key}: {values}")
    train_args = [
        json.loads((path.parent / "train_args.json").read_text(encoding="utf-8"))
        for path in record_paths
    ]
    for key in (
        "seed",
        "cv_protocol",
        "cv_folds",
        "epochs",
        "negative_schemes",
        "node_add_validation_gradient_alignment",
    ):
        values = {json.dumps(item[key], sort_keys=True) for item in train_args}
        if len(values) != 1:
            raise ValueError(f"fold training-argument mismatch for {key}: {values}")
    observed_fold_indices = {int(item["cv_fold_index"]) for item in train_args}
    if observed_fold_indices != set(range(args.expected_folds)):
        raise ValueError(f"unexpected CV fold indices: {observed_fold_indices}")

    target_dir = args.condition_dir / runner.safe_name(dataset)
    curve_dir = target_dir / "learning_curves"
    prediction_dir = target_dir / "predictions"
    curve_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir.mkdir(parents=True, exist_ok=True)
    curves: list[list[dict[str, float]]] = []
    curve_sources: list[str] = []
    predictions: list[dict[str, str]] = []
    for fold, record in enumerate(records):
        source_curve_dir = Path(record["learning_curve_plot"]).parent
        source_curves = list(source_curve_dir.glob("*fold*.csv"))
        if len(source_curves) != 1:
            raise ValueError(f"expected one curve for fold {fold + 1}, found {source_curves}")
        source_curve = source_curves[0]
        expected_suffix = f"fold{fold + 1}.csv"
        if not source_curve.name.endswith(expected_suffix):
            raise ValueError(f"unexpected fold curve name: {source_curve}")
        target_curve = curve_dir / source_curve.name
        shutil.copy2(source_curve, target_curve)
        curves.append(load_curve(source_curve))
        curve_sources.append(str(source_curve))

        rows = read_csv(Path(record["oof_predictions"]))
        observed_folds = {int(row["fold"]) for row in rows}
        if observed_folds != {fold}:
            raise ValueError(f"fold {fold + 1} prediction labels are {observed_folds}")
        predictions.extend(rows)

    total_graphs = int(records[0]["total_graphs"])
    graph_ids = [int(row["graph_id"]) for row in predictions]
    if len(predictions) != total_graphs or len(set(graph_ids)) != total_graphs:
        raise ValueError(
            f"OOF coverage mismatch: rows={len(predictions)}, unique_graphs={len(set(graph_ids))}, "
            f"expected={total_graphs}"
        )
    if set(graph_ids) != set(range(total_graphs)):
        raise ValueError("OOF graph IDs do not exactly cover the dataset index range")
    predictions.sort(key=lambda row: int(row["graph_id"]))
    prediction_name = Path(records[0]["oof_predictions"]).name
    prediction_path = prediction_dir / prediction_name
    write_csv(prediction_path, predictions)

    classes = sorted({int(row["true_label"]) for row in predictions})
    positions = {label: index for index, label in enumerate(classes)}
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    for prediction in predictions:
        matrix[
            positions[int(prediction["true_label"])],
            positions[int(prediction["predicted_label"])],
        ] += 1
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_totals > 0,
    )

    row = dict(records[0])
    for metric in ("test_acc", "val_acc"):
        values = np.asarray([float(record[f"{metric}_mean"]) for record in records])
        row[f"{metric}_mean"] = float(values.mean())
        row[f"{metric}_std"] = float(values.std())
    per_class = [json.loads(record["per_class_test_acc_mean"]) for record in records]
    row["per_class_test_acc_mean"] = json.dumps(
        {key: float(np.mean([values[key] for values in per_class])) for key in per_class[0]},
        sort_keys=True,
    )
    row["per_class_test_acc_std"] = json.dumps(
        {key: float(np.std([values[key] for values in per_class])) for key in per_class[0]},
        sort_keys=True,
    )
    trained_epochs = [json.loads(record["epochs_trained_per_fold"])[0] for record in records]
    row["splits"] = len(records)
    row["epochs_trained_mean"] = float(np.mean(trained_epochs))
    row["epochs_trained_per_fold"] = json.dumps(trained_epochs)
    row["train_seconds"] = float(sum(float(record["train_seconds"]) for record in records))
    row["oof_predictions"] = str(prediction_path)
    row["confusion_matrix"] = json.dumps({"classes": classes, "matrix": matrix.tolist()})
    row["confusion_matrix_normalized"] = json.dumps(
        {"classes": classes, "matrix": normalized.tolist()}
    )
    row["augmentation_diagnostics"] = json.dumps(
        aggregate_diagnostics(records), sort_keys=True
    )

    curve_stem = curve_sources[0].rsplit("_fold1.csv", 1)[0].split("/")[-1]
    plot_path = curve_dir / f"{curve_stem}_mean_std.png"
    plot_learning_curves(
        curves,
        plot_path,
        title=f"{dataset} / {row['model']} / {row['variant']} / {row['fusion']}",
    )
    row["learning_curve_plot"] = str(plot_path)

    summary = runner.summarize_rows([row])
    for directory in (args.condition_dir, target_dir):
        (directory / "context_aware_gnn_rows.json").write_text(
            json.dumps([row], indent=2), encoding="utf-8"
        )
        write_csv(directory / "context_aware_gnn_rows.csv", [row])
        (directory / "context_aware_gnn_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        write_csv(directory / "context_aware_gnn_summary.csv", summary)
    manifest = {
        "dataset": dataset,
        "expected_folds": args.expected_folds,
        "fold_records": [str(path) for path in record_paths],
        "curve_sources": curve_sources,
        "oof_rows": len(predictions),
        "unique_graph_ids": len(set(graph_ids)),
        "merged_record": row,
    }
    (args.condition_dir / "fold_merge_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return row


def aggregate_run(run_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted((run_dir / "workers").glob("*/context_aware_gnn_rows.json")):
        rows.extend(json.loads(path.read_text(encoding="utf-8")))
    if not rows:
        raise ValueError(f"no worker rows found under {run_dir}")
    summary = runner.summarize_rows(rows)
    (run_dir / "context_aware_gnn_rows.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    write_csv(run_dir / "context_aware_gnn_rows.csv", rows)
    (run_dir / "context_aware_gnn_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    write_csv(run_dir / "context_aware_gnn_summary.csv", summary)
    run_args = SimpleNamespace(
        **json.loads((run_dir / "run_args.json").read_text(encoding="utf-8"))
    )
    runner.write_report(run_dir, run_args, rows, [])
    return rows


def main() -> None:
    args = parse_args()
    row = merge_folds(args)
    if args.aggregate_run_dir is not None:
        aggregate_run(args.aggregate_run_dir)
    print(
        f"Merged {row['dataset']}: test={row['test_acc_mean']:.4f} ± {row['test_acc_std']:.4f}; "
        f"OOF={row['oof_predictions']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
