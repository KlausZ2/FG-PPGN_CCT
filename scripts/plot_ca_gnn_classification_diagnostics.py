#!/usr/bin/env python3
"""Plot CA-GNN learning curves and OOF confusion matrices.

The learning curves aggregate folds at each epoch and show the individual
folds behind the mean.  The graph-size view splits the out-of-fold (OOF)
predictions into dataset-level node-count tertiles before computing one
confusion matrix per size group.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from torch_geometric.datasets import TUDataset


REQUIRED_CURVE_COLUMNS = ("epoch", "train_total_loss", "val_loss", "val_acc")


def safe_name(value: str) -> str:
    return value.lower().replace("-", "_")


def load_rows(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"expected a list in {path}")
    return payload


def load_curve(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty learning curve: {path}")
    missing = [key for key in REQUIRED_CURVE_COLUMNS if key not in rows[0]]
    if missing:
        raise ValueError(f"missing curve columns {missing} in {path}")
    return {
        key: np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        for key in REQUIRED_CURVE_COLUMNS
    }


def curve_paths(record: dict) -> list[Path]:
    plot_path = Path(record["learning_curve_plot"])
    paths = sorted(plot_path.parent.glob("*fold*.csv"))
    if not paths:
        raise FileNotFoundError(f"no fold curves beside {plot_path}")
    return paths


def plot_curves(record: dict, destination: Path) -> dict:
    paths = curve_paths(record)
    curves = [load_curve(path) for path in paths]
    panels = (
        ("train_total_loss", "Training loss", "Total objective"),
        ("val_loss", "Validation loss", "Cross-entropy"),
        ("val_acc", "Validation metric", "Accuracy"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    summary: dict[str, dict[str, list[float]]] = {}
    for ax, (key, title, ylabel) in zip(axes, panels):
        max_epoch = max(len(curve[key]) for curve in curves)
        epochs = np.arange(1, max_epoch + 1)
        values = np.full((len(curves), max_epoch), np.nan, dtype=np.float64)
        for fold_index, curve in enumerate(curves):
            length = len(curve[key])
            values[fold_index, :length] = curve[key]
            ax.plot(curve["epoch"], curve[key], color="#4C78A8", alpha=0.18, linewidth=1.0)
        mean = np.nanmean(values, axis=0)
        std = np.nanstd(values, axis=0)
        active = np.sum(np.isfinite(values), axis=0)
        ax.plot(epochs, mean, color="#1F4E79", linewidth=2.3, label="fold mean")
        ax.fill_between(epochs, mean - std, mean + std, color="#4C78A8", alpha=0.22, label="±1 fold SD")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        if key == "val_acc":
            ax.set_ylim(0.0, 1.0)
        summary[key] = {
            "epoch": epochs.astype(int).tolist(),
            "mean": mean.tolist(),
            "std": std.tolist(),
            "active_folds": active.astype(int).tolist(),
        }
    fig.suptitle(
        f"{record['dataset']} — Backbone + CA-WL + GenHN ({len(curves)} folds)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return {"fold_curve_files": [str(path) for path in paths], "series": summary}


def load_predictions(path: Path) -> list[dict[str, int]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"graph_id", "fold", "true_label", "predicted_label"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"invalid OOF prediction file: {path}")
    return [{key: int(row[key]) for key in required} for row in rows]


def confusion_matrix(
    truth: np.ndarray,
    prediction: np.ndarray,
    classes: list[int],
) -> np.ndarray:
    positions = {label: index for index, label in enumerate(classes)}
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    for true_label, predicted_label in zip(truth, prediction):
        matrix[positions[int(true_label)], positions[int(predicted_label)]] += 1
    return matrix


def row_normalized(matrix: np.ndarray) -> np.ndarray:
    totals = matrix.sum(axis=1, keepdims=True)
    return np.divide(
        matrix,
        totals,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=totals > 0,
    )


def annotate_confusion(ax, matrix: np.ndarray, normalized: np.ndarray) -> None:
    threshold = float(normalized.max()) / 2.0 if normalized.size else 0.0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            color = "white" if normalized[row, column] > threshold else "#222222"
            ax.text(
                column,
                row,
                f"{matrix[row, column]}\n{normalized[row, column]:.1%}",
                ha="center",
                va="center",
                color=color,
                fontsize=10,
            )


def format_confusion_axes(ax, classes: list[int]) -> None:
    ax.set_xticks(range(len(classes)), [str(label) for label in classes])
    ax.set_yticks(range(len(classes)), [str(label) for label in classes])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")


def plot_confusion(
    truth: np.ndarray,
    prediction: np.ndarray,
    classes: list[int],
    dataset: str,
    destination: Path,
) -> dict:
    matrix = confusion_matrix(truth, prediction, classes)
    normalized = row_normalized(matrix)
    accuracy = float(np.mean(truth == prediction))
    fig, ax = plt.subplots(figsize=(6.2, 5.3))
    image = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    annotate_confusion(ax, matrix, normalized)
    format_confusion_axes(ax, classes)
    ax.set_title(f"{dataset} OOF confusion matrix\naccuracy = {accuracy:.3f}", fontweight="bold")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Fraction within true class")
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return {
        "classes": classes,
        "matrix": matrix.tolist(),
        "row_normalized": normalized.tolist(),
        "accuracy": accuracy,
    }


def size_groups(sizes: np.ndarray) -> tuple[np.ndarray, list[str], list[int]]:
    lower = int(np.quantile(sizes, 1.0 / 3.0, method="nearest"))
    upper = int(np.quantile(sizes, 2.0 / 3.0, method="nearest"))
    group = np.where(sizes <= lower, 0, np.where(sizes <= upper, 1, 2)).astype(int)
    labels = [f"Small (n ≤ {lower})", f"Medium ({lower} < n ≤ {upper})", f"Large (n > {upper})"]
    return group, labels, [lower, upper]


def plot_size_confusions(
    truth: np.ndarray,
    prediction: np.ndarray,
    sizes: np.ndarray,
    classes: list[int],
    dataset: str,
    destination: Path,
) -> dict:
    groups, labels, cut_points = size_groups(sizes)
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), sharex=True, sharey=True)
    payload: dict[str, object] = {"cut_points": cut_points, "groups": []}
    last_image = None
    for group_index, (ax, label) in enumerate(zip(axes, labels)):
        mask = groups == group_index
        matrix = confusion_matrix(truth[mask], prediction[mask], classes)
        normalized = row_normalized(matrix)
        last_image = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
        annotate_confusion(ax, matrix, normalized)
        format_confusion_axes(ax, classes)
        count = int(mask.sum())
        accuracy = float(np.mean(truth[mask] == prediction[mask])) if count else float("nan")
        size_min = int(sizes[mask].min()) if count else None
        size_max = int(sizes[mask].max()) if count else None
        ax.set_title(f"{label}\nN={count} · acc={accuracy:.3f}", fontweight="bold")
        payload["groups"].append(
            {
                "name": label,
                "count": count,
                "size_min": size_min,
                "size_max": size_max,
                "accuracy": accuracy,
                "matrix": matrix.tolist(),
                "row_normalized": normalized.tolist(),
            }
        )
    fig.suptitle(
        f"{dataset} OOF confusion matrices by graph size (number of nodes)",
        fontsize=13,
        fontweight="bold",
    )
    if last_image is not None:
        colorbar_axis = fig.add_axes((0.94, 0.14, 0.016, 0.64))
        colorbar = fig.colorbar(last_image, cax=colorbar_axis)
        colorbar.set_label("Fraction within true class")
    fig.subplots_adjust(left=0.06, right=0.90, bottom=0.13, top=0.80, wspace=0.28)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return payload


def short_kernel_name(name: str) -> str:
    match = re.search(r"([123]-WL h=\d+)", name)
    return match.group(1) if match else name


def annotate_float_matrix(ax, matrix: np.ndarray, *, vmin: float, vmax: float) -> None:
    midpoint = (vmin + vmax) / 2.0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = float(matrix[row, column])
            color = "#222222" if value > midpoint else "white"
            ax.text(
                column,
                row,
                f"{value:.3f}",
                ha="center",
                va="center",
                color=color,
                fontweight="bold",
                fontsize=10,
            )


def plot_wl_informativeness_covariance(record: dict, destination: Path) -> dict:
    npz_path = Path(record["wl_npz"])
    metadata_path = npz_path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as stored:
        kernel_names = [str(value) for value in stored["kernel_names"].tolist()]
        informativeness = np.asarray(stored["informative_scores"], dtype=np.float64)
    covariances = metadata["covariances"]
    if informativeness.shape[1] != len(kernel_names):
        raise ValueError(
            f"informativeness/kernel mismatch in {npz_path}: "
            f"{informativeness.shape} versus {len(kernel_names)} names"
        )
    missing = [name for name in kernel_names if name not in covariances]
    if missing:
        raise ValueError(f"missing covariance matrices in {metadata_path}: {missing}")

    classes = [int(value) for value in covariances[kernel_names[0]]["classes"]]
    covariance_matrices = [
        np.asarray(covariances[name]["matrix"], dtype=np.float64) for name in kernel_names
    ]
    finite_covariance = np.concatenate([matrix.ravel() for matrix in covariance_matrices])
    finite_covariance = finite_covariance[np.isfinite(finite_covariance)]
    covariance_min = float(finite_covariance.min())
    covariance_max = float(finite_covariance.max())
    if abs(covariance_max - covariance_min) < 1.0e-12:
        covariance_max = covariance_min + 1.0e-6

    fig, axes = plt.subplots(1, len(kernel_names) + 1, figsize=(5.4 * (len(kernel_names) + 1), 4.8))
    if not isinstance(axes, np.ndarray):
        axes = np.asarray([axes])

    info_ax = axes[0]
    info_image = info_ax.imshow(informativeness, cmap="viridis", aspect="auto", vmin=0.0, vmax=1.0)
    annotate_float_matrix(info_ax, informativeness, vmin=0.0, vmax=1.0)
    info_ax.set_xticks(
        range(len(kernel_names)), [short_kernel_name(name) for name in kernel_names], rotation=15, ha="right"
    )
    info_ax.set_yticks(range(len(classes)), [str(label) for label in classes])
    info_ax.set_xlabel("R-WL kernel")
    info_ax.set_ylabel("Anchor class")
    info_ax.set_title("Informativeness", fontweight="bold")
    info_colorbar = fig.colorbar(info_image, ax=info_ax, fraction=0.046, pad=0.04)
    info_colorbar.set_label("Class/kernel scaler")

    for ax, name, matrix in zip(axes[1:], kernel_names, covariance_matrices):
        covariance_image = ax.imshow(
            matrix,
            cmap="viridis",
            aspect="auto",
            vmin=covariance_min,
            vmax=covariance_max,
        )
        annotate_float_matrix(ax, matrix, vmin=covariance_min, vmax=covariance_max)
        ax.set_xticks(range(len(classes)), [str(label) for label in classes])
        ax.set_yticks(range(len(classes)), [str(label) for label in classes])
        ax.set_xlabel("Class")
        ax.set_ylabel("Class")
        ax.set_title(f"Covariance: {short_kernel_name(name)}", fontweight="bold")
        colorbar = fig.colorbar(covariance_image, ax=ax, fraction=0.046, pad=0.04)
        colorbar.set_label("Mean normalized K")

    fig.suptitle(
        f"{record['dataset']} — R-WL informativeness / covariance",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.015,
        "informativeness(c,k) = clip((C[c,c] − max₍d≠c₎ C[c,d]) / "
        "(1 − max₍d≠c₎ C[c,d]), 0, 1)",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return {
        "source_npz": str(npz_path),
        "source_metadata": str(metadata_path),
        "classes": classes,
        "kernel_names": kernel_names,
        "informativeness": informativeness.tolist(),
        "covariances": {
            name: {"classes": classes, "matrix": matrix.tolist()}
            for name, matrix in zip(kernel_names, covariance_matrices)
        },
        "informativeness_metric": (
            "clip((C_k[c,c] - max_{d!=c} C_k[c,d]) / "
            "(1 - max_{d!=c} C_k[c,d]), 0, 1)"
        ),
    }


def attach_graph_sizes(
    predictions: list[dict[str, int]],
    *,
    dataset_name: str,
    data_root: Path,
) -> list[dict[str, int]]:
    dataset = TUDataset(root=str(data_root), name=dataset_name)
    if len(predictions) != len(dataset):
        raise ValueError(
            f"OOF predictions contain {len(predictions)} rows, but {dataset_name} has {len(dataset)} graphs"
        )
    seen: set[int] = set()
    enriched: list[dict[str, int]] = []
    for row in predictions:
        graph_id = int(row["graph_id"])
        if graph_id in seen:
            raise ValueError(f"duplicate OOF graph_id {graph_id} for {dataset_name}")
        if graph_id < 0 or graph_id >= len(dataset):
            raise ValueError(f"OOF graph_id {graph_id} is outside {dataset_name}")
        seen.add(graph_id)
        dataset_label = int(dataset[graph_id].y.item())
        if dataset_label != int(row["true_label"]):
            raise ValueError(
                f"label mismatch for {dataset_name} graph {graph_id}: OOF={row['true_label']}, data={dataset_label}"
            )
        enriched.append({**row, "graph_size": int(dataset[graph_id].num_nodes)})
    if len(seen) != len(dataset):
        raise ValueError(f"OOF predictions do not cover every {dataset_name} graph")
    return sorted(enriched, key=lambda row: row["graph_id"])


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def process_dataset(record: dict, args: argparse.Namespace) -> dict:
    dataset = str(record["dataset"])
    output_dir = args.output_dir / safe_name(dataset)
    output_dir.mkdir(parents=True, exist_ok=True)
    curve_summary = plot_curves(record, output_dir / "learning_curves.png")
    prediction_path = Path(record["oof_predictions"])
    predictions = load_predictions(prediction_path)
    enriched = attach_graph_sizes(predictions, dataset_name=dataset, data_root=args.data_root)
    write_csv(output_dir / "oof_predictions_with_graph_size.csv", enriched)
    truth = np.asarray([row["true_label"] for row in enriched], dtype=np.int64)
    predicted = np.asarray([row["predicted_label"] for row in enriched], dtype=np.int64)
    sizes = np.asarray([row["graph_size"] for row in enriched], dtype=np.int64)
    classes = sorted(set(truth.tolist()) | set(predicted.tolist()))
    confusion_summary = plot_confusion(
        truth, predicted, classes, dataset, output_dir / "confusion_matrix.png"
    )
    size_summary = plot_size_confusions(
        truth,
        predicted,
        sizes,
        classes,
        dataset,
        output_dir / "confusion_matrix_by_graph_size.png",
    )
    wl_summary = plot_wl_informativeness_covariance(
        record, output_dir / "r_wl_informativeness_covariance.png"
    )
    summary = {
        "dataset": dataset,
        "model": record["model"],
        "fusion": record["fusion"],
        "variant": record["variant"],
        "context_variant": record["context_variant"],
        "wl2_pair_mode": record["wl2_pair_mode"],
        "test_acc_mean": float(record["test_acc_mean"]),
        "test_acc_std": float(record["test_acc_std"]),
        "val_acc_mean": float(record["val_acc_mean"]),
        "val_acc_std": float(record["val_acc_std"]),
        "augmentation_diagnostics": json.loads(record["augmentation_diagnostics"]),
        "oof_prediction_source": str(prediction_path),
        "graph_size": {
            "min": int(sizes.min()),
            "max": int(sizes.max()),
            "mean": float(sizes.mean()),
            "median": float(np.median(sizes)),
        },
        "curves": curve_summary,
        "confusion": confusion_summary,
        "confusion_by_graph_size": size_summary,
        "r_wl_informativeness_covariance": wl_summary,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def format_percent(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def write_diagnostics_report(args: argparse.Namespace, summaries: list[dict]) -> Path:
    run_args_path = args.run_dir / "run_args.json"
    run_args = json.loads(run_args_path.read_text(encoding="utf-8"))
    lines = [
        "# Backbone + CA-WL + GenHN Diagnostics",
        "",
        "## Protocol",
        "",
        "- Model condition: Backbone + current CA-WL + generative hard negatives (GenHN)",
        f"- Datasets: {', '.join(summary['dataset'] for summary in summaries)}",
        f"- Seed: {run_args['seed']}",
        f"- Evaluation: {run_args['cv_folds']}-fold {run_args['cv_protocol']} cross-validation, "
        f"{run_args['epochs']} epochs per fold",
        "- Checkpoint selection: test prediction from the epoch with best validation accuracy in each fold",
        "- Confusion matrices: pooled out-of-fold (OOF) test predictions; every source graph appears exactly once",
        "- Curves: individual fold traces, fold mean, and ±1 fold standard deviation",
        "",
        "## Results",
        "",
        "| Dataset | Backbone | Fusion | 2-WL pairs | Validation accuracy | Mean fold test accuracy | Pooled OOF accuracy | Confusion matrix |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for summary in summaries:
        confusion = summary["confusion"]["matrix"]
        lines.append(
            f"| {summary['dataset']} | {summary['model']} | {summary['fusion']} | "
            f"{summary['wl2_pair_mode']} | "
            f"{format_percent(summary['val_acc_mean'])} ± {format_percent(summary['val_acc_std'])} | "
            f"{format_percent(summary['test_acc_mean'])} ± {format_percent(summary['test_acc_std'])} | "
            f"{format_percent(summary['confusion']['accuracy'])} | "
            f"`{json.dumps(confusion, separators=(',', ':'))}` |"
        )

    lines.extend(
        [
            "",
            "## GenHN activity",
            "",
            "| Dataset | Generated candidates | Eligible anchor exposures | Pre-alignment accepted | Final accepted |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for summary in summaries:
        diagnostics = summary["augmentation_diagnostics"]
        lines.append(
            f"| {summary['dataset']} | "
            f"{int(diagnostics.get('node_add_hard_negative_generated_count', 0)):,} | "
            f"{int(diagnostics.get('node_add_hard_negative_eligible_anchor_count', 0)):,} | "
            f"{int(diagnostics.get('node_add_hard_negative_pre_alignment_selected_count', 0)):,} | "
            f"{int(diagnostics.get('node_add_hard_negative_selected_count', 0)):,} |"
        )

    lines.extend(
        [
            "",
            "## Accuracy by graph size",
            "",
            "Node-count cut points are dataset-level tertiles. Ties at a cut point remain in the lower group.",
            "",
            "| Dataset | Size group | Graphs | Node range | Accuracy | Confusion matrix |",
            "|---|---|---:|---|---:|---|",
        ]
    )
    for summary in summaries:
        for group in summary["confusion_by_graph_size"]["groups"]:
            size_range = f"{group['size_min']}–{group['size_max']}"
            lines.append(
                f"| {summary['dataset']} | {group['name']} | {group['count']} | {size_range} | "
                f"{format_percent(group['accuracy'])} | "
                f"`{json.dumps(group['matrix'], separators=(',', ':'))}` |"
            )

    lines.extend(
        [
            "",
            "## R-WL informativeness",
            "",
            "Rows are anchor classes; columns follow the selected 1-WL and 2-WL kernels shown in each figure.",
            "",
            "| Dataset | Kernel columns | Informativeness matrix |",
            "|---|---|---|",
        ]
    )
    for summary in summaries:
        wl = summary["r_wl_informativeness_covariance"]
        kernels = ", ".join(short_kernel_name(name) for name in wl["kernel_names"])
        rounded = [[round(float(value), 4) for value in row] for row in wl["informativeness"]]
        lines.append(
            f"| {summary['dataset']} | {kernels} | "
            f"`{json.dumps(rounded, separators=(',', ':'))}` |"
        )

    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "Each `diagnostics/<dataset>/` directory contains:",
            "",
            "- `learning_curves.png`: training loss, validation loss, and validation accuracy",
            "- `confusion_matrix.png`: pooled OOF confusion matrix",
            "- `confusion_matrix_by_graph_size.png`: OOF matrices for small, medium, and large graphs",
            "- `r_wl_informativeness_covariance.png`: R-WL informativeness and covariance matrices",
            "- `oof_predictions_with_graph_size.csv`: OOF rows with exact node count",
            "- `summary.json`: machine-readable plotted values",
            "",
            "Combined machine-readable summary: `diagnostics/summary.json`",
        ]
    )
    report_path = args.run_dir / "DIAGNOSTICS_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=["NCI1", "IMDB-BINARY"])
    parser.add_argument("--data-root", type=Path, default=Path("data/TUDataset"))
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    args.datasets = [name.upper() for name in args.datasets]
    if args.output_dir is None:
        args.output_dir = args.run_dir / "diagnostics"
    return args


def main() -> None:
    args = parse_args()
    rows_path = args.run_dir / "context_aware_gnn_rows.json"
    rows = load_rows(rows_path)
    selected: list[dict] = []
    for dataset in args.datasets:
        matches = [row for row in rows if str(row.get("dataset", "")).upper() == dataset]
        if len(matches) != 1:
            raise ValueError(f"expected exactly one row for {dataset} in {rows_path}, found {len(matches)}")
        selected.append(matches[0])
    summaries = [process_dataset(record, args) for record in selected]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    report_path = write_diagnostics_report(args, summaries)
    for summary in summaries:
        print(
            f"{summary['dataset']}: OOF accuracy={summary['confusion']['accuracy']:.4f}; "
            f"diagnostics={args.output_dir / safe_name(summary['dataset'])}",
            flush=True,
        )
    print(f"Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
