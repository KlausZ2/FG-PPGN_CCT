#!/usr/bin/env python3
"""Run previous node-label masks with best Soft 1/2-WL h settings."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


BEST_H = {
    "MUTAG": (4, 2),
    "PTC_MR": (7, 4),
}


def safe_name(name: str) -> str:
    return name.lower().replace("-", "_")


def mask_name(mask: list[int]) -> str:
    if not mask:
        return "no_mask"
    return "mask_" + "_".join(str(item) for item in mask)


def load_previous_masks(path: Path, datasets: list[str]) -> dict[str, list[dict]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    masks: dict[str, list[dict]] = {}
    for dataset in datasets:
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        dataset_rows.sort(key=lambda row: int(row["mask_index"]))
        masks[dataset] = dataset_rows
    return masks


def load_summary(path: Path) -> dict:
    rows = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    for row in rows:
        if row["variant"] == "wlcl":
            return row
    raise RuntimeError(f"missing wlcl row in {path}")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    for dataset in sorted({row["dataset"] for row in rows}):
        ds_rows = [row for row in rows if row["dataset"] == dataset]
        random_rows = [row for row in ds_rows if row["mask_kind"] == "random"]
        values = np.asarray([float(row["soft_wlcl_acc"]) for row in random_rows], dtype=float)
        no_mask = next(row for row in ds_rows if row["mask_kind"] == "none")
        best = (
            max(random_rows, key=lambda row: (float(row["soft_wlcl_acc"]), -float(row["soft_wlcl_std"])))
            if random_rows
            else no_mask
        )
        summary.append(
            {
                "dataset": dataset,
                "h1": int(best["h1"]),
                "h2": int(best["h2"]),
                "random_masks": len(random_rows),
                "no_mask_soft_wlcl_acc": float(no_mask["soft_wlcl_acc"]),
                "median_random_soft_wlcl_acc": float(np.median(values)) if values.size else float("nan"),
                "mean_random_soft_wlcl_acc": float(np.mean(values)) if values.size else float("nan"),
                "best_mask": best["mask_labels"],
                "best_soft_wlcl_acc": float(best["soft_wlcl_acc"]),
                "best_soft_wlcl_std": float(best["soft_wlcl_std"]),
                "best_minus_no_mask": float(best["soft_wlcl_acc"]) - float(no_mask["soft_wlcl_acc"]),
            }
        )
    return summary


def write_report(path: Path, rows: list[dict], summary: list[dict]) -> None:
    lines = [
        "# Soft Best-h Node-label Mask Sweep",
        "",
        "Reuses masks from the previous node-label mask sweep and runs WLCL only.",
        "",
        "## Summary",
        "",
        "| Dataset | h1 | h2 | No-mask Soft WLCL | Median Random | Best Mask | Best Soft WLCL | Best - No Mask |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['dataset']} | {row['h1']} | {row['h2']} | "
            f"{row['no_mask_soft_wlcl_acc']:.4f} | {row['median_random_soft_wlcl_acc']:.4f} | "
            f"{row['best_mask']} | {row['best_soft_wlcl_acc']:.4f} +/- {row['best_soft_wlcl_std']:.4f} | "
            f"{row['best_minus_no_mask']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## All Masks",
            "",
            "| Dataset | Mask | Prev Hard WLCL | Soft Best-h WLCL | Soft - Prev Hard | Seconds |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['mask_labels']} | {row['prev_hard_wlcl_acc']:.4f} | "
            f"{row['soft_wlcl_acc']:.4f} | {row['soft_minus_prev_hard_wlcl']:+.4f} | "
            f"{row['train_seconds']:.1f} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--results-dir", type=Path, default=Path("results/gin_gine_wl"))
    parser.add_argument("--previous-summary", type=Path, default=Path("results/gin_gine_wl/node_label_mask_sweep_12wl_h33_maxnodes100_5fold_50ep/mask_sweep_summary.json"))
    parser.add_argument("--run-name", type=str, default="soft_best_h_previous_masks_5fold_50ep")
    parser.add_argument("--datasets", nargs="*", default=["MUTAG", "PTC_MR"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--soft-wl-dim", type=int, default=128)
    parser.add_argument("--soft-wl-epochs", type=int, default=5)
    parser.add_argument("--soft-wl-samples-per-graph", type=int, default=64)
    parser.add_argument("--soft-wl-negatives", type=int, default=5)
    parser.add_argument("--soft-wl-batch-size", type=int, default=65536)
    parser.add_argument("--contrastive-weight", type=float, default=0.1)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.results_dir = args.repo_root / args.results_dir
    previous_summary = args.repo_root / args.previous_summary
    parent_dir = args.results_dir / args.run_name
    parent_dir.mkdir(parents=True, exist_ok=True)
    train_script = args.repo_root / "scripts" / "train_gin_gine_wl_node_labels.py"
    previous = load_previous_masks(previous_summary, args.datasets)

    aggregate_rows: list[dict] = []
    for dataset in args.datasets:
        h1, h2 = BEST_H[dataset]
        for prev_row in previous[dataset]:
            mask = json.loads(prev_row["mask_labels"])
            name = mask_name(mask)
            child_run_name = f"{args.run_name}_{safe_name(dataset)}_{name}"
            run_dir = args.results_dir / child_run_name
            if not (run_dir / "summary.json").exists() or args.force:
                cmd = [
                    sys.executable,
                    str(train_script),
                    "--mode",
                    "wlcl",
                    "--datasets",
                    dataset,
                    "--epochs",
                    str(args.epochs),
                    "--cv-folds",
                    str(args.cv_folds),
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
                    str(h1),
                    "--h2",
                    str(h2),
                    "--wl-match-mode",
                    "soft",
                    "--soft-wl-dim",
                    str(args.soft_wl_dim),
                    "--soft-wl-epochs",
                    str(args.soft_wl_epochs),
                    "--soft-wl-samples-per-graph",
                    str(args.soft_wl_samples_per_graph),
                    "--soft-wl-negatives",
                    str(args.soft_wl_negatives),
                    "--soft-wl-batch-size",
                    str(args.soft_wl_batch_size),
                    "--soft-wl-device",
                    "cuda",
                    "--contrastive-weight",
                    str(args.contrastive_weight),
                    "--node-label-mask-name",
                    name,
                    "--no-figure4",
                ]
                if mask:
                    cmd.extend(["--node-label-mask", *[str(item) for item in mask]])
                print(f"\n=== {dataset}/{name} h1={h1} h2={h2} ===", flush=True)
                subprocess.run(cmd, cwd=args.repo_root, check=True)
            else:
                print(f"{dataset}/{name}: reusing {run_dir}", flush=True)

            wlcl = load_summary(run_dir)
            row = {
                "dataset": dataset,
                "mask_kind": prev_row["mask_kind"],
                "mask_index": int(prev_row["mask_index"]),
                "mask_size": int(prev_row["mask_size"]),
                "mask_labels": prev_row["mask_labels"],
                "h1": h1,
                "h2": h2,
                "prev_hard_wlcl_acc": float(prev_row["wlcl_acc"]),
                "prev_hard_wlcl_std": float(prev_row["wlcl_std"]),
                "prev_hard_delta": float(prev_row["delta"]),
                "soft_wlcl_acc": float(wlcl["test_acc_mean"]),
                "soft_wlcl_std": float(wlcl["test_acc_std"]),
                "soft_minus_prev_hard_wlcl": float(wlcl["test_acc_mean"]) - float(prev_row["wlcl_acc"]),
                "selected_graphs": int(wlcl["selected_graphs"]),
                "max_nodes_selected": int(wlcl["max_nodes_selected"]),
                "train_seconds": float(wlcl["train_seconds"]),
                "run_dir": str(run_dir),
            }
            aggregate_rows.append(row)
            write_csv(parent_dir / "soft_best_h_mask_results.partial.csv", aggregate_rows)
            summary = summarize(aggregate_rows)
            write_csv(parent_dir / "soft_best_h_mask_summary.partial.csv", summary)

    summary = summarize(aggregate_rows)
    write_csv(parent_dir / "soft_best_h_mask_results.csv", aggregate_rows)
    write_csv(parent_dir / "soft_best_h_mask_summary.csv", summary)
    (parent_dir / "soft_best_h_mask_results.json").write_text(json.dumps(aggregate_rows, indent=2), encoding="utf-8")
    write_report(parent_dir / "SOFT_BEST_H_MASK_REPORT.md", aggregate_rows, summary)
    print(f"Saved results to {parent_dir / 'soft_best_h_mask_results.csv'}")
    print(f"Saved summary to {parent_dir / 'soft_best_h_mask_summary.csv'}")
    print(f"Saved report to {parent_dir / 'SOFT_BEST_H_MASK_REPORT.md'}")


if __name__ == "__main__":
    main()
