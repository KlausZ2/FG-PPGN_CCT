#!/usr/bin/env python3
"""Run exhaustive MUTAG node-label mask combinations for Soft 1/2-WL h1=4,h2=2."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np


MUTAG_LABELS = list(range(7))


def mask_name(mask: tuple[int, ...]) -> str:
    if not mask:
        return "no_mask"
    return "mask_" + "_".join(str(item) for item in mask)


def all_masks(max_size: int) -> list[tuple[int, ...]]:
    masks: list[tuple[int, ...]] = [()]
    for size in range(1, max_size + 1):
        masks.extend(itertools.combinations(MUTAG_LABELS, size))
    return masks


def load_wlcl_summary(run_dir: Path) -> dict:
    rows = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    for row in rows:
        if row["variant"] == "wlcl":
            return row
    raise RuntimeError(f"missing wlcl row in {run_dir}")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_cuda_devices(value: str) -> list[str]:
    value = value.strip()
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def child_run_name(args: argparse.Namespace, mask: tuple[int, ...]) -> str:
    return f"{args.run_name}_{mask_name(mask)}"


def row_from_run(args: argparse.Namespace, mask_index: int, mask: tuple[int, ...], run_dir: Path) -> dict:
    wlcl = load_wlcl_summary(run_dir)
    return {
        "dataset": "MUTAG",
        "mask_index": mask_index,
        "mask_size": len(mask),
        "mask_labels": json.dumps(list(mask)),
        "h1": 4,
        "h2": 2,
        "soft_wlcl_acc": float(wlcl["test_acc_mean"]),
        "soft_wlcl_std": float(wlcl["test_acc_std"]),
        "selected_graphs": int(wlcl["selected_graphs"]),
        "max_nodes_selected": int(wlcl["max_nodes_selected"]),
        "train_seconds": float(wlcl["train_seconds"]),
        "run_dir": str(run_dir),
    }


def build_command(args: argparse.Namespace, train_script: Path, mask: tuple[int, ...]) -> list[str]:
    name = mask_name(mask)
    cmd = [
        sys.executable,
        str(train_script),
        "--mode",
        "wlcl",
        "--datasets",
        "MUTAG",
        "--epochs",
        str(args.epochs),
        "--cv-folds",
        str(args.cv_folds),
        "--batch-size",
        str(args.batch_size),
        "--run-name",
        child_run_name(args, mask),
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
        "4",
        "--h2",
        "2",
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
    return cmd


def run_one(
    *,
    args: argparse.Namespace,
    train_script: Path,
    mask_index: int,
    mask: tuple[int, ...],
    cuda_device: str | None,
) -> dict:
    run_dir = args.results_dir / child_run_name(args, mask)
    if (run_dir / "summary.json").exists() and not args.force:
        return row_from_run(args, mask_index, mask, run_dir)

    run_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if cuda_device is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
    if args.threads_per_worker > 0:
        env["OMP_NUM_THREADS"] = str(args.threads_per_worker)
        env["MKL_NUM_THREADS"] = str(args.threads_per_worker)
        env["OPENBLAS_NUM_THREADS"] = str(args.threads_per_worker)

    log_path = run_dir / "runner_subprocess.log"
    cmd = build_command(args, train_script, mask)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '')}\n")
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        subprocess.run(cmd, cwd=args.repo_root, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    return row_from_run(args, mask_index, mask, run_dir)


def summarize(rows: list[dict]) -> dict:
    no_mask = next(row for row in rows if int(row["mask_size"]) == 0)
    masked = [row for row in rows if int(row["mask_size"]) > 0]
    values = np.asarray([float(row["soft_wlcl_acc"]) for row in masked], dtype=float)
    best = max(rows, key=lambda row: (float(row["soft_wlcl_acc"]), -float(row["soft_wlcl_std"])))
    return {
        "dataset": "MUTAG",
        "h1": 4,
        "h2": 2,
        "label_count": len(MUTAG_LABELS),
        "mask_size_min": 0,
        "mask_size_max": max(int(row["mask_size"]) for row in rows),
        "total_runs": len(rows),
        "masked_runs": len(masked),
        "no_mask_soft_wlcl_acc": float(no_mask["soft_wlcl_acc"]),
        "no_mask_soft_wlcl_std": float(no_mask["soft_wlcl_std"]),
        "median_masked_soft_wlcl_acc": float(np.median(values)) if values.size else float("nan"),
        "mean_masked_soft_wlcl_acc": float(np.mean(values)) if values.size else float("nan"),
        "best_mask": best["mask_labels"],
        "best_mask_size": int(best["mask_size"]),
        "best_soft_wlcl_acc": float(best["soft_wlcl_acc"]),
        "best_soft_wlcl_std": float(best["soft_wlcl_std"]),
        "best_minus_no_mask": float(best["soft_wlcl_acc"]) - float(no_mask["soft_wlcl_acc"]),
    }


def write_report(path: Path, rows: list[dict], summary: dict) -> None:
    top_rows = sorted(rows, key=lambda row: float(row["soft_wlcl_acc"]), reverse=True)[:20]
    lines = [
        "# MUTAG Soft h1=4,h2=2 Exhaustive Node-label Mask Sweep",
        "",
        "Soft 1/2-WL WLCL only. Masks enumerate all MUTAG node-label subsets of sizes 1 through 5 plus no mask.",
        "",
        "## Summary",
        "",
        "| Total Runs | No Mask | Median Masked | Best Mask | Best Soft WLCL | Best - No Mask |",
        "|---:|---:|---:|---|---:|---:|",
        (
            f"| {summary['total_runs']} | "
            f"{summary['no_mask_soft_wlcl_acc']:.4f} +/- {summary['no_mask_soft_wlcl_std']:.4f} | "
            f"{summary['median_masked_soft_wlcl_acc']:.4f} | "
            f"{summary['best_mask']} | "
            f"{summary['best_soft_wlcl_acc']:.4f} +/- {summary['best_soft_wlcl_std']:.4f} | "
            f"{summary['best_minus_no_mask']:+.4f} |"
        ),
        "",
        "## Top 20",
        "",
        "| Rank | Mask Size | Mask | Soft WLCL | Std | Seconds |",
        "|---:|---:|---|---:|---:|---:|",
    ]
    for rank, row in enumerate(top_rows, start=1):
        lines.append(
            f"| {rank} | {row['mask_size']} | {row['mask_labels']} | "
            f"{float(row['soft_wlcl_acc']):.4f} | {float(row['soft_wlcl_std']):.4f} | "
            f"{float(row['train_seconds']):.1f} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--results-dir", type=Path, default=Path("results/gin_gine_wl"))
    parser.add_argument("--run-name", type=str, default="mutag_soft_h42_exhaustive_masks_1to5_5fold_50ep")
    parser.add_argument("--max-mask-size", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--soft-wl-dim", type=int, default=128)
    parser.add_argument("--soft-wl-epochs", type=int, default=5)
    parser.add_argument("--soft-wl-samples-per-graph", type=int, default=64)
    parser.add_argument("--soft-wl-negatives", type=int, default=5)
    parser.add_argument("--soft-wl-batch-size", type=int, default=65536)
    parser.add_argument("--contrastive-weight", type=float, default=0.1)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cuda-devices", type=str, default="")
    parser.add_argument("--threads-per-worker", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_mask_size < 0 or args.max_mask_size > len(MUTAG_LABELS):
        raise ValueError(f"--max-mask-size must be between 0 and {len(MUTAG_LABELS)}")

    args.results_dir = args.repo_root / args.results_dir
    parent_dir = args.results_dir / args.run_name
    parent_dir.mkdir(parents=True, exist_ok=True)
    train_script = args.repo_root / "scripts" / "train_gin_gine_wl_node_labels.py"
    masks = all_masks(args.max_mask_size)
    cuda_devices = parse_cuda_devices(args.cuda_devices)
    jobs = max(1, int(args.jobs))
    print(
        f"MUTAG labels={MUTAG_LABELS}; mask sizes 0..{args.max_mask_size}; total runs={len(masks)}; "
        f"jobs={jobs}; cuda_devices={cuda_devices or ['default']}",
        flush=True,
    )

    rows_by_index: dict[int, dict] = {}
    pending: list[tuple[int, tuple[int, ...]]] = []
    for mask_index, mask in enumerate(masks):
        run_dir = args.results_dir / child_run_name(args, mask)
        if (run_dir / "summary.json").exists() and not args.force:
            rows_by_index[mask_index] = row_from_run(args, mask_index, mask, run_dir)
        else:
            pending.append((mask_index, mask))

    completed_before = len(rows_by_index)
    print(f"Reusing completed runs: {completed_before}; pending runs: {len(pending)}", flush=True)

    def write_partials() -> None:
        ordered_rows = [rows_by_index[idx] for idx in sorted(rows_by_index)]
        write_csv(parent_dir / "mutag_soft_h42_exhaustive_mask_results.partial.csv", ordered_rows)
        if any(int(row["mask_size"]) == 0 for row in ordered_rows):
            write_csv(parent_dir / "mutag_soft_h42_exhaustive_mask_summary.partial.csv", [summarize(ordered_rows)])

    write_partials()

    with ThreadPoolExecutor(max_workers=jobs) as executor:
        futures = {}
        for task_idx, (mask_index, mask) in enumerate(pending):
            cuda_device = cuda_devices[task_idx % len(cuda_devices)] if cuda_devices else None
            future = executor.submit(
                run_one,
                args=args,
                train_script=train_script,
                mask_index=mask_index,
                mask=mask,
                cuda_device=cuda_device,
            )
            futures[future] = (mask_index, mask, cuda_device)

        for future in as_completed(futures):
            mask_index, mask, cuda_device = futures[future]
            row = future.result()
            rows_by_index[mask_index] = row
            done = len(rows_by_index)
            print(
                f"Done {done}/{len(masks)}: {mask_name(mask)} on cuda={cuda_device or 'default'} "
                f"acc={float(row['soft_wlcl_acc']):.4f}",
                flush=True,
            )
            write_partials()

    rows = [rows_by_index[idx] for idx in sorted(rows_by_index)]
    summary = summarize(rows)
    write_csv(parent_dir / "mutag_soft_h42_exhaustive_mask_results.csv", rows)
    write_csv(parent_dir / "mutag_soft_h42_exhaustive_mask_summary.csv", [summary])
    (parent_dir / "mutag_soft_h42_exhaustive_mask_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    write_report(parent_dir / "MUTAG_SOFT_H42_EXHAUSTIVE_MASK_REPORT.md", rows, summary)
    print(f"Saved results to {parent_dir / 'mutag_soft_h42_exhaustive_mask_results.csv'}")
    print(f"Saved summary to {parent_dir / 'mutag_soft_h42_exhaustive_mask_summary.csv'}")
    print(f"Saved report to {parent_dir / 'MUTAG_SOFT_H42_EXHAUSTIVE_MASK_REPORT.md'}")


if __name__ == "__main__":
    main()
