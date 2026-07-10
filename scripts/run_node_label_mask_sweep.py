#!/usr/bin/env python3
"""Run fixed-scaler WLCL sweeps over node-label masks for MUTAG and PTC_MR."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DATASETS = {
    "MUTAG": {
        "labels": list(range(7)),
        "random_trials": 10,
        "min_mask": 1,
        "max_mask": 3,
    },
    "PTC_MR": {
        "labels": list(range(18)),
        "random_trials": 20,
        "min_mask": 1,
        "max_mask": 10,
    },
}


def safe_name(name: str) -> str:
    return name.lower().replace("-", "_")


def format_float(value: float, digits: int = 4) -> str:
    if value is None or not math.isfinite(float(value)):
        return "NA"
    return f"{float(value):.{digits}f}"


def unique_random_masks(labels: list[int], trials: int, min_mask: int, max_mask: int, seed: int) -> list[tuple[int, ...]]:
    rng = random.Random(seed)
    masks: set[tuple[int, ...]] = set()
    attempts = 0
    while len(masks) < trials:
        attempts += 1
        if attempts > 10000:
            raise RuntimeError("could not sample enough unique masks")
        size = rng.randint(min_mask, max_mask)
        mask = tuple(sorted(rng.sample(labels, size)))
        masks.add(mask)
    return sorted(masks, key=lambda item: (len(item), item))


def mask_name(mask: tuple[int, ...]) -> str:
    if not mask:
        return "no_mask"
    return "mask_" + "_".join(str(item) for item in mask)


def load_records(run_dir: Path) -> list[dict]:
    return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))


def record_by_variant(records: list[dict], variant: str) -> dict:
    for record in records:
        if record["variant"] == variant:
            return record
    raise KeyError(f"missing variant {variant}")


def run_one(
    *,
    train_script: Path,
    dataset: str,
    mask: tuple[int, ...],
    parent_name: str,
    args,
) -> Path:
    name = mask_name(mask)
    child_run_name = f"{parent_name}_{safe_name(dataset)}_{name}"
    run_dir = args.results_dir / child_run_name
    if (run_dir / "summary.json").exists() and not args.force:
        print(f"{dataset}/{name}: reusing {run_dir}", flush=True)
        return run_dir

    cmd = [
        sys.executable,
        str(train_script),
        "--mode",
        "both",
        "--datasets",
        dataset,
        "--epochs",
        str(args.epochs),
        "--cv-folds",
        str(args.cv_folds),
        "--cv-protocol",
        "paper",
        "--max-nodes",
        str(args.max_nodes),
        "--batch-size",
        str(args.batch_size),
        "--run-name",
        child_run_name,
        "--models",
        "gin",
        "--feature-policy",
        "gin-paper",
        "--pooling",
        "auto",
        "--wl-orders",
        "1",
        "2",
        "--h1",
        str(args.h),
        "--h2",
        str(args.h),
        "--hidden-dim",
        str(args.hidden_dim),
        "--num-layers",
        str(args.num_layers),
        "--affinity-mode",
        "fixed",
        "--node-label-mask-name",
        name,
    ]
    if mask:
        cmd.extend(["--node-label-mask", *[str(item) for item in mask]])

    print(f"\n=== {dataset}/{name} labels={list(mask)} ===", flush=True)
    subprocess.run(cmd, cwd=args.repo_root, check=True, env=os.environ.copy())
    return run_dir


def write_aggregate(rows: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "mask_sweep_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "mask_sweep_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def load_best_metadata(row: dict) -> tuple[dict, np.lib.npyio.NpzFile | None]:
    metadata_path = Path(row["run_dir"]) / f"wl_{safe_name(row['dataset'])}.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    npz = None
    npz_path = metadata.get("npz")
    if npz_path and Path(npz_path).exists():
        npz = np.load(npz_path)
    return metadata, npz


def plot_matrix(ax, matrix: np.ndarray, xlabels: list[str], ylabels: list[str], title: str, *, cmap: str, vmin: float, vmax: float) -> None:
    if matrix.size == 0:
        ax.axis("off")
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.text(0.5, 0.5, "NA", ha="center", va="center", fontsize=8)
        return
    if abs(vmax - vmin) < 1.0e-12:
        vmax = vmin + 1.0e-6
    ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(xlabels)))
    ax.set_yticks(range(len(ylabels)))
    ax.set_xticklabels(xlabels, fontsize=6)
    ax.set_yticklabels(ylabels, fontsize=6)
    ax.tick_params(length=0)
    ax.set_title(title, fontsize=9, fontweight="bold")
    threshold = (vmin + vmax) / 2.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "black" if matrix[i, j] > threshold else "white"
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=6.5, fontweight="bold", color=color)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_report(rows: list[dict], out_dir: Path, args) -> Path:
    datasets = list(DATASETS)
    fig = plt.figure(figsize=(22, 6.2))
    grid = fig.add_gridspec(
        len(datasets),
        5,
        left=0.035,
        right=0.99,
        top=0.83,
        bottom=0.08,
        wspace=0.42,
        hspace=0.48,
        width_ratios=[1.35, 1.3, 1.0, 1.0, 0.9],
    )
    fig.suptitle("Node-label Mask Sweep: GIN vs Fixed-Scaler WLCL (1/2-WL h=3)", fontsize=15, fontweight="bold", y=0.96)
    fig.text(
        0.5,
        0.91,
        f"Using all graphs with nodes <= {args.max_nodes}; 1-WL and 2-WL both h={args.h}; fixed WL covariance informativeness scaler.",
        ha="center",
        fontsize=8,
        color="#444444",
    )

    for row_idx, dataset in enumerate(datasets):
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        random_rows = [row for row in dataset_rows if row["mask_kind"] == "random"]
        no_mask = next(row for row in dataset_rows if row["mask_kind"] == "none")
        best_wlcl = max(random_rows, key=lambda row: float(row["wlcl_acc"]))
        best_delta = max(random_rows, key=lambda row: float(row["delta"]))
        random_values = np.asarray([float(row["wlcl_acc"]) for row in random_rows], dtype=float)
        baseline_values = np.asarray([float(row["gin_acc"]) for row in random_rows], dtype=float)
        median = float(np.median(random_values))

        ax = fig.add_subplot(grid[row_idx, 0])
        ax.axis("off")
        display_name = "PTC_MR (PTC)" if dataset == "PTC_MR" else dataset
        ax.text(0.0, 0.94, display_name, fontsize=10, fontweight="bold", ha="left", va="top")
        ax.text(0.0, 0.74, f"no-mask WLCL: {float(no_mask['wlcl_acc']):.3f}", fontsize=8, ha="left")
        ax.text(0.0, 0.60, f"random median WLCL: {median:.3f}", fontsize=8, ha="left")
        ax.text(0.0, 0.46, f"best WLCL acc: {float(best_wlcl['wlcl_acc']):.3f}", fontsize=8, fontweight="bold", ha="left")
        ax.text(0.0, 0.33, f"best WLCL mask: {best_wlcl['mask_labels']}", fontsize=7, ha="left", color="#555555")
        ax.text(0.0, 0.20, f"best delta: {float(best_delta['delta']):+.3f}", fontsize=8, fontweight="bold", ha="left")
        ax.text(0.0, 0.08, f"delta mask: {best_delta['mask_labels']}", fontsize=7, ha="left", color="#555555")

        ax = fig.add_subplot(grid[row_idx, 1])
        ax.boxplot([baseline_values, random_values], tick_labels=["GIN", "WLCL"], showmeans=True, patch_artist=True)
        ax.scatter(np.ones_like(baseline_values), baseline_values, s=12, alpha=0.55)
        ax.scatter(np.ones_like(random_values) * 2, random_values, s=12, alpha=0.55)
        ax.axhline(float(no_mask["wlcl_acc"]), color="#00876c", linestyle="--", linewidth=1.2, label="no-mask WLCL")
        ax.set_ylim(0.0, 1.0)
        ax.set_title("Random-mask test acc", fontsize=9, fontweight="bold")
        ax.tick_params(labelsize=7)
        if row_idx == 0:
            ax.legend(fontsize=6, loc="lower right")

        metadata, npz = load_best_metadata(best_wlcl)
        covariances = metadata.get("covariances", {})
        cov_mats = [np.asarray(info["matrix"], dtype=float) for info in covariances.values()]
        cov_vmin = min(float(mat.min()) for mat in cov_mats) if cov_mats else 0.0
        cov_vmax = max(float(mat.max()) for mat in cov_mats) if cov_mats else 1.0
        for col, wl_name in enumerate(["1-WL", "2-WL"], start=2):
            info = covariances.get(wl_name, {})
            matrix = np.asarray(info.get("matrix", []), dtype=float)
            labels = [str(item) for item in info.get("classes", [])]
            plot_matrix(fig.add_subplot(grid[row_idx, col]), matrix, labels, labels, f"Best-WLCL {wl_name} cov", cmap="viridis", vmin=cov_vmin, vmax=cov_vmax)

        ax = fig.add_subplot(grid[row_idx, 4])
        if npz is not None and "class_scalers" in npz:
            scalers = np.asarray(npz["class_scalers"], dtype=float)
            orders = [f"{int(order)}WL" for order in npz["orders"]]
            classes = [str(idx) for idx in range(scalers.shape[0])]
            plot_matrix(ax, scalers, orders, classes, "Best-WLCL scaler", cmap="YlGnBu", vmin=0.0, vmax=max(1.0e-6, float(scalers.max())))
        else:
            plot_matrix(ax, np.asarray([]), [], [], "Best-WLCL scaler", cmap="YlGnBu", vmin=0.0, vmax=1.0)

    out_path = out_dir / "node_label_mask_sweep_report.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_markdown(rows: list[dict], out_dir: Path, image_path: Path) -> Path:
    lines = [
        "# Node-label Mask Sweep Report",
        "",
        f"- Figure: `{image_path.as_posix()}`",
        f"- Summary CSV: `{(out_dir / 'mask_sweep_summary.csv').as_posix()}`",
        "",
        "| Dataset | Setting | GIN | WLCL | Delta | Mask |",
        "|---|---|---:|---:|---:|---|",
    ]
    for dataset in DATASETS:
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        no_mask = next(row for row in dataset_rows if row["mask_kind"] == "none")
        random_rows = [row for row in dataset_rows if row["mask_kind"] == "random"]
        best_wlcl = max(random_rows, key=lambda row: float(row["wlcl_acc"]))
        best_delta = max(random_rows, key=lambda row: float(row["delta"]))
        median_wlcl = float(np.median([float(row["wlcl_acc"]) for row in random_rows]))
        median_gin = float(np.median([float(row["gin_acc"]) for row in random_rows]))
        lines.append(f"| {dataset} | no mask | {format_float(no_mask['gin_acc'])} | {format_float(no_mask['wlcl_acc'])} | {format_float(no_mask['delta'])} | [] |")
        lines.append(f"| {dataset} | random median | {format_float(median_gin)} | {format_float(median_wlcl)} | {format_float(median_wlcl - median_gin)} | median over random masks |")
        lines.append(f"| {dataset} | random best WLCL acc | {format_float(best_wlcl['gin_acc'])} | {format_float(best_wlcl['wlcl_acc'])} | {format_float(best_wlcl['delta'])} | {best_wlcl['mask_labels']} |")
        lines.append(f"| {dataset} | random best delta | {format_float(best_delta['gin_acc'])} | {format_float(best_delta['wlcl_acc'])} | {format_float(best_delta['delta'])} | {best_delta['mask_labels']} |")
    path = out_dir / "NODE_LABEL_MASK_SWEEP_REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--results-dir", type=Path, default=Path("results/gin_gine_wl"))
    parser.add_argument("--run-name", type=str, default="node_label_mask_sweep_12wl_h33_maxnodes100_5fold_50ep")
    parser.add_argument("--seed", type=int, default=20260704)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-nodes", type=int, default=100)
    parser.add_argument("--h", type=int, default=3)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.results_dir = args.repo_root / args.results_dir

    train_script = args.repo_root / "scripts" / "train_gin_gine_wl_node_labels.py"
    parent_dir = args.results_dir / args.run_name
    parent_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for dataset_idx, (dataset, config) in enumerate(DATASETS.items()):
        masks = [tuple()]
        masks.extend(
            unique_random_masks(
                config["labels"],
                config["random_trials"],
                config["min_mask"],
                config["max_mask"],
                args.seed + dataset_idx * 1000,
            )
        )
        for mask_idx, mask in enumerate(masks):
            run_dir = run_one(
                train_script=train_script,
                dataset=dataset,
                mask=mask,
                parent_name=args.run_name,
                args=args,
            )
            records = load_records(run_dir)
            baseline = record_by_variant(records, "baseline")
            wlcl = record_by_variant(records, "wlcl")
            row = {
                "dataset": dataset,
                "mask_kind": "none" if not mask else "random",
                "mask_index": mask_idx,
                "mask_size": len(mask),
                "mask_labels": json.dumps(list(mask)),
                "gin_acc": float(baseline["test_acc_mean"]),
                "gin_std": float(baseline["test_acc_std"]),
                "wlcl_acc": float(wlcl["test_acc_mean"]),
                "wlcl_std": float(wlcl["test_acc_std"]),
                "delta": float(wlcl["test_acc_mean"]) - float(baseline["test_acc_mean"]),
                "selected_graphs": int(wlcl["selected_graphs"]),
                "max_nodes_selected": int(wlcl["max_nodes_selected"]),
                "run_dir": str(run_dir),
            }
            rows.append(row)
            write_aggregate(rows, parent_dir)

    write_aggregate(rows, parent_dir)
    image_path = plot_report(rows, parent_dir, args)
    md_path = write_markdown(rows, parent_dir, image_path)
    print(f"Saved aggregate CSV to {parent_dir / 'mask_sweep_summary.csv'}")
    print(f"Saved aggregate JSON to {parent_dir / 'mask_sweep_summary.json'}")
    print(f"Saved image report to {image_path}")
    print(f"Saved markdown report to {md_path}")


if __name__ == "__main__":
    main()
