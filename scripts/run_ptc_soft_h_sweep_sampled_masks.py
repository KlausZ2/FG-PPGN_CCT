#!/usr/bin/env python3
"""Run PTC_MR Soft 1/2-WL h1,h2 sweep over sampled node-label masks."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from torch_geometric.datasets import TUDataset


DATASET = "PTC_MR"


def safe_name(value: str) -> str:
    return value.lower().replace("-", "_")


def safe_mask_name(mask: tuple[int, ...]) -> str:
    if not mask:
        return "no_mask"
    return "mask_" + "_".join(str(item) for item in mask)


def parse_cuda_devices(value: str) -> list[str]:
    value = value.strip()
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def label_count(data_root: Path) -> int:
    dataset = TUDataset(root=str(data_root), name=DATASET)
    if dataset.num_features <= 0:
        raise RuntimeError(f"{DATASET} has no node features to mask")
    return int(dataset.num_features)


def sampled_masks(
    *,
    labels: list[int],
    min_size: int,
    max_size: int,
    samples_per_size: int,
    seed: int,
) -> list[tuple[int, ...]]:
    masks: list[tuple[int, ...]] = [tuple()]
    rng = random.Random(seed)
    for size in range(min_size, max_size + 1):
        all_count = math.comb(len(labels), size)
        if samples_per_size >= all_count:
            masks.extend(itertools.combinations(labels, size))
            continue
        picked: set[tuple[int, ...]] = set()
        while len(picked) < samples_per_size:
            picked.add(tuple(sorted(rng.sample(labels, size))))
        masks.extend(sorted(picked))
    return masks


def load_wlcl_summary(run_dir: Path) -> dict:
    rows = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    for row in rows:
        if row["variant"] == "wlcl":
            return row
    raise RuntimeError(f"missing wlcl row in {run_dir}")


def child_run_name(args: argparse.Namespace, h1: int, h2: int, mask: tuple[int, ...]) -> str:
    return f"{args.run_name}_h1_{h1}_h2_{h2}_{safe_mask_name(mask)}"


def row_from_run(
    args: argparse.Namespace,
    combo_index: int,
    h1: int,
    h2: int,
    mask_index: int,
    mask: tuple[int, ...],
    run_dir: Path,
) -> dict:
    wlcl = load_wlcl_summary(run_dir)
    return {
        "dataset": DATASET,
        "combo_index": combo_index,
        "h1": h1,
        "h2": h2,
        "mask_index": mask_index,
        "mask_size": len(mask),
        "mask_labels": json.dumps(list(mask)),
        "sample_seed": int(args.seed),
        "soft_wlcl_acc": float(wlcl["test_acc_mean"]),
        "soft_wlcl_std": float(wlcl["test_acc_std"]),
        "selected_graphs": int(wlcl["selected_graphs"]),
        "max_nodes_selected": int(wlcl["max_nodes_selected"]),
        "train_seconds": float(wlcl["train_seconds"]),
        "run_dir": str(run_dir),
    }


def build_command(args: argparse.Namespace, train_script: Path, h1: int, h2: int, mask: tuple[int, ...]) -> list[str]:
    name = safe_mask_name(mask)
    cmd = [
        sys.executable,
        str(train_script),
        "--mode",
        "wlcl",
        "--datasets",
        DATASET,
        "--epochs",
        str(args.epochs),
        "--cv-folds",
        str(args.cv_folds),
        "--batch-size",
        str(args.batch_size),
        "--run-name",
        child_run_name(args, h1, h2, mask),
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
    return cmd


def run_one(
    *,
    args: argparse.Namespace,
    train_script: Path,
    combo_index: int,
    h1: int,
    h2: int,
    mask_index: int,
    mask: tuple[int, ...],
    cuda_device: str | None,
) -> dict:
    run_dir = args.results_dir / child_run_name(args, h1, h2, mask)
    if (run_dir / "summary.json").exists() and not args.force:
        return row_from_run(args, combo_index, h1, h2, mask_index, mask, run_dir)

    run_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if cuda_device is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
    if args.threads_per_worker > 0:
        env["OMP_NUM_THREADS"] = str(args.threads_per_worker)
        env["MKL_NUM_THREADS"] = str(args.threads_per_worker)
        env["OPENBLAS_NUM_THREADS"] = str(args.threads_per_worker)

    cmd = build_command(args, train_script, h1, h2, mask)
    log_path = run_dir / "runner_subprocess.log"
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '')}\n")
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        subprocess.run(cmd, cwd=args.repo_root, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    return row_from_run(args, combo_index, h1, h2, mask_index, mask, run_dir)


def summarize_overall(rows: list[dict]) -> dict:
    values = np.asarray([float(row["soft_wlcl_acc"]) for row in rows], dtype=float)
    best = max(rows, key=lambda row: (float(row["soft_wlcl_acc"]), -float(row["soft_wlcl_std"])))
    return {
        "dataset": DATASET,
        "total_runs": len(rows),
        "h1_min": min(int(row["h1"]) for row in rows),
        "h1_max": max(int(row["h1"]) for row in rows),
        "h2_min": min(int(row["h2"]) for row in rows),
        "h2_max": max(int(row["h2"]) for row in rows),
        "mask_size_min": min(int(row["mask_size"]) for row in rows),
        "mask_size_max": max(int(row["mask_size"]) for row in rows),
        "median_soft_wlcl_acc": float(np.median(values)),
        "mean_soft_wlcl_acc": float(np.mean(values)),
        "best_h1": int(best["h1"]),
        "best_h2": int(best["h2"]),
        "best_mask": best["mask_labels"],
        "best_mask_size": int(best["mask_size"]),
        "best_soft_wlcl_acc": float(best["soft_wlcl_acc"]),
        "best_soft_wlcl_std": float(best["soft_wlcl_std"]),
    }


def summarize_by_h(rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    for h1, h2 in sorted({(int(row["h1"]), int(row["h2"])) for row in rows}):
        group = [row for row in rows if int(row["h1"]) == h1 and int(row["h2"]) == h2]
        no_mask = next(row for row in group if int(row["mask_size"]) == 0)
        masked = [row for row in group if int(row["mask_size"]) > 0]
        values = np.asarray([float(row["soft_wlcl_acc"]) for row in masked], dtype=float)
        best = max(group, key=lambda row: (float(row["soft_wlcl_acc"]), -float(row["soft_wlcl_std"])))
        out.append(
            {
                "dataset": DATASET,
                "h1": h1,
                "h2": h2,
                "runs": len(group),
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
        )
    return out


def summarize_by_mask_size(rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    for size in sorted({int(row["mask_size"]) for row in rows}):
        group = [row for row in rows if int(row["mask_size"]) == size]
        values = np.asarray([float(row["soft_wlcl_acc"]) for row in group], dtype=float)
        best = max(group, key=lambda row: (float(row["soft_wlcl_acc"]), -float(row["soft_wlcl_std"])))
        out.append(
            {
                "dataset": DATASET,
                "mask_size": size,
                "runs": len(group),
                "median_soft_wlcl_acc": float(np.median(values)),
                "mean_soft_wlcl_acc": float(np.mean(values)),
                "best_h1": int(best["h1"]),
                "best_h2": int(best["h2"]),
                "best_mask": best["mask_labels"],
                "best_soft_wlcl_acc": float(best["soft_wlcl_acc"]),
                "best_soft_wlcl_std": float(best["soft_wlcl_std"]),
            }
        )
    return out


def write_report(path: Path, rows: list[dict], overall: dict, by_h: list[dict], by_mask_size: list[dict]) -> None:
    top_rows = sorted(rows, key=lambda row: float(row["soft_wlcl_acc"]), reverse=True)[:30]
    lines = [
        "# PTC_MR Soft h1/h2 and Sampled Node-label Mask Sweep",
        "",
        "Soft 1/2-WL WLCL only. h1 enumerates 5..9, h2 enumerates 2..6.",
        "Masks include no mask plus 50 sampled subsets for each size 4..14.",
        "",
        "## Overall",
        "",
        "| Runs | Median | Best h1 | Best h2 | Best Mask | Best Soft WLCL |",
        "|---:|---:|---:|---:|---|---:|",
        (
            f"| {overall['total_runs']} | {overall['median_soft_wlcl_acc']:.4f} | "
            f"{overall['best_h1']} | {overall['best_h2']} | {overall['best_mask']} | "
            f"{overall['best_soft_wlcl_acc']:.4f} +/- {overall['best_soft_wlcl_std']:.4f} |"
        ),
        "",
        "## Top 30",
        "",
        "| Rank | h1 | h2 | Mask Size | Mask | Soft WLCL | Std |",
        "|---:|---:|---:|---:|---|---:|---:|",
    ]
    for rank, row in enumerate(top_rows, start=1):
        lines.append(
            f"| {rank} | {row['h1']} | {row['h2']} | {row['mask_size']} | {row['mask_labels']} | "
            f"{float(row['soft_wlcl_acc']):.4f} | {float(row['soft_wlcl_std']):.4f} |"
        )

    lines.extend(
        [
            "",
            "## Best By h",
            "",
            "| h1 | h2 | No Mask | Median Masked | Best Mask | Best Soft WLCL | Best - No Mask |",
            "|---:|---:|---:|---:|---|---:|---:|",
        ]
    )
    for row in sorted(by_h, key=lambda item: float(item["best_soft_wlcl_acc"]), reverse=True):
        lines.append(
            f"| {row['h1']} | {row['h2']} | {row['no_mask_soft_wlcl_acc']:.4f} | "
            f"{row['median_masked_soft_wlcl_acc']:.4f} | {row['best_mask']} | "
            f"{row['best_soft_wlcl_acc']:.4f} +/- {row['best_soft_wlcl_std']:.4f} | "
            f"{row['best_minus_no_mask']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## Best By Mask Size",
            "",
            "| Mask Size | Runs | Median | Best h1 | Best h2 | Best Mask | Best Soft WLCL |",
            "|---:|---:|---:|---:|---:|---|---:|",
        ]
    )
    for row in by_mask_size:
        lines.append(
            f"| {row['mask_size']} | {row['runs']} | {row['median_soft_wlcl_acc']:.4f} | "
            f"{row['best_h1']} | {row['best_h2']} | {row['best_mask']} | "
            f"{row['best_soft_wlcl_acc']:.4f} +/- {row['best_soft_wlcl_std']:.4f} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/gin_gine_wl"))
    parser.add_argument("--run-name", type=str, default="ptc_mr_soft_h5to9_h2to6_masks4to14_sample50_5fold_50ep")
    parser.add_argument("--h1-min", type=int, default=5)
    parser.add_argument("--h1-max", type=int, default=9)
    parser.add_argument("--h2-min", type=int, default=2)
    parser.add_argument("--h2-max", type=int, default=6)
    parser.add_argument("--min-mask-size", type=int, default=4)
    parser.add_argument("--max-mask-size", type=int, default=14)
    parser.add_argument("--samples-per-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260711)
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
    parser.add_argument("--threads-per-worker", type=int, default=2)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.h1_min, args.h2_min) < 0 or args.h1_max < args.h1_min or args.h2_max < args.h2_min:
        raise ValueError("invalid h range")

    args.repo_root = args.repo_root.resolve()
    args.data_root = args.repo_root / args.data_root
    args.results_dir = args.repo_root / args.results_dir
    labels = list(range(label_count(args.data_root)))
    if args.min_mask_size < 0 or args.max_mask_size > len(labels) or args.max_mask_size < args.min_mask_size:
        raise ValueError(f"mask sizes must be between 0 and {len(labels)}")

    parent_dir = args.results_dir / args.run_name
    parent_dir.mkdir(parents=True, exist_ok=True)
    train_script = args.repo_root / "scripts" / "train_gin_gine_wl_node_labels.py"
    masks = sampled_masks(
        labels=labels,
        min_size=args.min_mask_size,
        max_size=args.max_mask_size,
        samples_per_size=args.samples_per_size,
        seed=args.seed,
    )
    h_pairs = list(itertools.product(range(args.h1_min, args.h1_max + 1), range(args.h2_min, args.h2_max + 1)))
    combos = [
        (combo_index, h1, h2, mask_index, mask)
        for combo_index, (h1, h2, mask_index, mask) in enumerate(
            (h1, h2, mask_index, mask)
            for h1, h2 in h_pairs
            for mask_index, mask in enumerate(masks)
        )
    ]
    cuda_devices = parse_cuda_devices(args.cuda_devices)
    jobs = max(1, int(args.jobs))
    total = len(combos)
    print(
        f"{DATASET} labels={labels}; h_pairs={len(h_pairs)} masks={len(masks)} total={total}; "
        f"jobs={jobs}; cuda_devices={cuda_devices or ['default']}",
        flush=True,
    )
    print(
        f"mask sizes: no_mask + {args.samples_per_size} sampled masks per size "
        f"{args.min_mask_size}..{args.max_mask_size}; seed={args.seed}",
        flush=True,
    )
    if args.dry_run:
        return

    rows_by_index: dict[int, dict] = {}
    pending: list[tuple[int, int, int, int, tuple[int, ...]]] = []
    for combo_index, h1, h2, mask_index, mask in combos:
        run_dir = args.results_dir / child_run_name(args, h1, h2, mask)
        if (run_dir / "summary.json").exists() and not args.force:
            rows_by_index[combo_index] = row_from_run(args, combo_index, h1, h2, mask_index, mask, run_dir)
        else:
            pending.append((combo_index, h1, h2, mask_index, mask))
    print(f"Reusing completed runs: {len(rows_by_index)}; pending runs: {len(pending)}", flush=True)

    results_path = parent_dir / "ptc_mr_soft_h_sampled_masks_results.csv"
    partial_path = parent_dir / "ptc_mr_soft_h_sampled_masks_results.partial.csv"
    start = time.time()

    def ordered_rows() -> list[dict]:
        return [rows_by_index[idx] for idx in sorted(rows_by_index)]

    def checkpoint(force: bool = False) -> None:
        if not force and len(rows_by_index) % max(1, args.checkpoint_every) != 0:
            return
        write_csv(partial_path, ordered_rows())

    checkpoint(force=True)

    with ThreadPoolExecutor(max_workers=jobs) as executor:
        futures = {}
        for task_idx, (combo_index, h1, h2, mask_index, mask) in enumerate(pending):
            cuda_device = cuda_devices[task_idx % len(cuda_devices)] if cuda_devices else None
            future = executor.submit(
                run_one,
                args=args,
                train_script=train_script,
                combo_index=combo_index,
                h1=h1,
                h2=h2,
                mask_index=mask_index,
                mask=mask,
                cuda_device=cuda_device,
            )
            futures[future] = (combo_index, h1, h2, mask, cuda_device)

        for future in as_completed(futures):
            combo_index, h1, h2, mask, cuda_device = futures[future]
            row = future.result()
            rows_by_index[combo_index] = row
            done = len(rows_by_index)
            elapsed = max(1.0e-6, time.time() - start)
            rate = done / elapsed
            remaining = max(0, total - done)
            eta = remaining / rate if rate > 0 else float("inf")
            print(
                f"Done {done}/{total}: h1={h1} h2={h2} {safe_mask_name(mask)} "
                f"cuda={cuda_device or 'default'} acc={float(row['soft_wlcl_acc']):.4f} "
                f"eta={eta / 60.0:.1f}m",
                flush=True,
            )
            checkpoint()

    rows = ordered_rows()
    write_csv(results_path, rows)
    (parent_dir / "ptc_mr_soft_h_sampled_masks_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    overall = summarize_overall(rows)
    by_h = summarize_by_h(rows)
    by_mask_size = summarize_by_mask_size(rows)
    write_csv(parent_dir / "ptc_mr_soft_h_sampled_masks_overall_summary.csv", [overall])
    write_csv(parent_dir / "ptc_mr_soft_h_sampled_masks_by_h_summary.csv", by_h)
    write_csv(parent_dir / "ptc_mr_soft_h_sampled_masks_by_mask_size_summary.csv", by_mask_size)
    write_report(parent_dir / "PTC_MR_SOFT_H_SAMPLED_MASKS_REPORT.md", rows, overall, by_h, by_mask_size)
    print(f"Saved results to {results_path}")
    print(f"Saved overall summary to {parent_dir / 'ptc_mr_soft_h_sampled_masks_overall_summary.csv'}")
    print(f"Saved by-h summary to {parent_dir / 'ptc_mr_soft_h_sampled_masks_by_h_summary.csv'}")
    print(f"Saved report to {parent_dir / 'PTC_MR_SOFT_H_SAMPLED_MASKS_REPORT.md'}")


if __name__ == "__main__":
    main()
