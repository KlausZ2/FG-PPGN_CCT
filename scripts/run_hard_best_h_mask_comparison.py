#!/usr/bin/env python3
"""Run hard-matching WLCL on best h/mask configs and compare with soft sweep."""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from run_soft_equal_init_lr_sweep import (
    append_mask_args,
    command_common,
    load_best_configs,
    load_summary_row,
    mask_name,
    parse_cuda_devices,
    run_baseline,
    run_command,
    safe_name,
    write_csv,
)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run_hard_fold(
    args: argparse.Namespace,
    dataset: str,
    config: dict,
    fold: int,
    cuda_device: str | None,
) -> tuple[dict, Path]:
    mask = list(config["mask"])
    name = mask_name(mask)
    run_name = f"{args.run_name}_{safe_name(dataset)}_hard_fold{fold}_{name}"
    cmd = command_common(args, dataset, run_name)
    cmd.extend(
        [
            "--mode",
            "wlcl",
            "--cv-fold-index",
            str(fold),
            "--wl-orders",
            "1",
            "2",
            "--h1",
            str(config["h1"]),
            "--h2",
            str(config["h2"]),
            "--wl-match-mode",
            "hard",
            "--contrastive-weight",
            str(args.contrastive_weight),
        ]
    )
    append_mask_args(cmd, mask, name)
    run_dir = run_command(args, run_name, cmd, cuda_device)
    return load_summary_row(run_dir, "wlcl"), run_dir


def aggregate_hard_rows(fold_rows: list[dict], configs: dict[str, dict]) -> list[dict]:
    rows: list[dict] = []
    for dataset in sorted({row["dataset"] for row in fold_rows}):
        group = sorted([row for row in fold_rows if row["dataset"] == dataset], key=lambda row: int(row["fold"]))
        tests = np.asarray([float(row["fold_test_acc"]) for row in group], dtype=float)
        vals = np.asarray([float(row["fold_val_acc"]) for row in group], dtype=float)
        config = configs[dataset]
        rows.append(
            {
                "dataset": dataset,
                "h1": int(config["h1"]),
                "h2": int(config["h2"]),
                "mask_labels": json.dumps(list(config["mask"])),
                "hard_wlcl_acc": float(np.mean(tests)),
                "hard_wlcl_std": float(np.std(tests)),
                "hard_val_acc_mean": float(np.mean(vals)),
                "hard_val_acc_std": float(np.std(vals)),
                "folds": len(group),
                "selected_graphs": int(group[0]["selected_graphs"]) if group else 0,
                "max_nodes_selected": int(group[0]["max_nodes_selected"]) if group else 0,
                "train_seconds": float(np.sum([float(row["train_seconds"]) for row in group])),
                "run_dir": ";".join(row["run_dir"] for row in group),
            }
        )
    return rows


def best_soft_rows(path: Path) -> dict[str, dict]:
    rows = read_csv(path)
    best: dict[str, dict] = {}
    for row in rows:
        dataset = row["dataset"]
        current = best.get(dataset)
        if current is None or (
            float(row["soft_equal_wlcl_acc"]),
            -float(row["soft_equal_wlcl_std"]),
        ) > (
            float(current["soft_equal_wlcl_acc"]),
            -float(current["soft_equal_wlcl_std"]),
        ):
            best[dataset] = row
    return best


def write_comparison_report(path: Path, comparison_rows: list[dict]) -> None:
    lines = [
        "# Hard Matching vs Equal-init Soft Matching",
        "",
        "Uses the same best h/mask configs as the equal-init soft sweep and the same 5-fold nested CV protocol.",
        "",
        "| Dataset | h1 | h2 | Mask | GIN | GIN+mask | Hard WLCL | Best Soft lr | Best Soft WLCL | Soft - Hard | Hard - GIN | Hard - GIN+mask |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison_rows:
        lines.append(
            f"| {row['dataset']} | {row['h1']} | {row['h2']} | {row['mask_labels']} | "
            f"{float(row['gin_baseline_acc']):.4f} | {float(row['gin_mask_acc']):.4f} | "
            f"{float(row['hard_wlcl_acc']):.4f} +/- {float(row['hard_wlcl_std']):.4f} | "
            f"{float(row['best_soft_wl_lr']):.5g} | "
            f"{float(row['best_soft_equal_wlcl_acc']):.4f} +/- {float(row['best_soft_equal_wlcl_std']):.4f} | "
            f"{float(row['best_soft_minus_hard']):+.4f} | "
            f"{float(row['hard_minus_gin_baseline']):+.4f} | "
            f"{float(row['hard_minus_gin_mask']):+.4f} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--results-dir", type=Path, default=Path("results/gin_gine_wl"))
    parser.add_argument("--best-summary", type=Path, default=Path("results/gin_gine_wl/soft_best_h_previous_masks_5fold_50ep/soft_best_h_mask_summary.csv"))
    parser.add_argument("--soft-run-name", type=str, default="soft_equal_init_best_h_mask_lr_sweep_fold_parallel_5fold_50ep")
    parser.add_argument("--run-name", type=str, default="hard_best_h_mask_fold_parallel_5fold_50ep")
    parser.add_argument("--datasets", nargs="*", default=["MUTAG", "PTC_MR"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-protocol", choices=["nested", "paper"], default="nested")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr-decay-step", type=int, default=50)
    parser.add_argument("--lr-decay-gamma", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--contrastive-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--cuda-devices", type=str, default="")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.repo_root = args.repo_root.resolve()
    args.results_dir = (args.repo_root / args.results_dir).resolve()
    args.best_summary = (args.repo_root / args.best_summary).resolve()
    args.train_script = args.repo_root / "scripts" / "train_gin_gine_wl_node_labels.py"
    out_dir = args.results_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = load_best_configs(args.best_summary, args.datasets)
    cuda_devices = parse_cuda_devices(args.cuda_devices)
    baseline_device = cuda_devices[0] if cuda_devices else None
    baselines: dict[str, dict] = {}
    baseline_dirs: dict[str, dict[str, str]] = {}
    for dataset in args.datasets:
        config = configs[dataset]
        mask = list(config["mask"])
        baseline_no_mask, baseline_no_mask_dir = run_baseline(args, dataset, [], "no_mask", baseline_device)
        baseline_mask, baseline_mask_dir = run_baseline(args, dataset, mask, "best_mask", baseline_device)
        baselines[dataset] = {"no_mask": baseline_no_mask, "mask": baseline_mask}
        baseline_dirs[dataset] = {"no_mask": str(baseline_no_mask_dir), "mask": str(baseline_mask_dir)}

    tasks: list[tuple[str, int, str | None]] = []
    for dataset in args.datasets:
        for fold in range(args.cv_folds):
            idx = len(tasks)
            cuda_device = cuda_devices[idx % len(cuda_devices)] if cuda_devices else None
            tasks.append((dataset, fold, cuda_device))

    fold_rows: list[dict] = []
    max_workers = max(1, min(args.workers, len(tasks)))
    print(
        f"Submitting {len(tasks)} hard-matching fold jobs with {max_workers} workers; "
        f"threads/job={args.threads}; cuda_devices={cuda_devices or ['inherited']}",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for dataset, fold, cuda_device in tasks:
            futures[executor.submit(run_hard_fold, args, dataset, configs[dataset], fold, cuda_device)] = (
                dataset,
                fold,
                cuda_device,
            )
        for future in as_completed(futures):
            dataset, fold, cuda_device = futures[future]
            print(f"collect hard {dataset} fold={fold} cuda={cuda_device}", flush=True)
            wlcl, run_dir = future.result()
            row = {
                "dataset": dataset,
                "fold": int(fold),
                "fold_test_acc": float(wlcl["test_acc_mean"]),
                "fold_val_acc": float(wlcl["val_acc_mean"]),
                "selected_graphs": int(wlcl["selected_graphs"]),
                "max_nodes_selected": int(wlcl["max_nodes_selected"]),
                "train_seconds": float(wlcl["train_seconds"]),
                "run_dir": str(run_dir),
            }
            fold_rows.append(row)
            fold_rows.sort(key=lambda item: (item["dataset"], int(item["fold"])))
            write_csv(out_dir / "hard_fold_results.partial.csv", fold_rows)

    hard_rows = aggregate_hard_rows(fold_rows, configs)
    write_csv(out_dir / "hard_fold_results.csv", fold_rows)
    write_csv(out_dir / "hard_summary.csv", hard_rows)

    soft_path = args.results_dir / args.soft_run_name / "soft_equal_init_lr_results.csv"
    soft_best = best_soft_rows(soft_path)
    comparison_rows = []
    for hard_row in hard_rows:
        dataset = hard_row["dataset"]
        soft_row = soft_best[dataset]
        gin_baseline_acc = float(soft_row["gin_baseline_acc"])
        gin_baseline_std = float(soft_row["gin_baseline_std"])
        gin_mask_acc = float(soft_row["gin_mask_acc"])
        gin_mask_std = float(soft_row["gin_mask_std"])
        comparison_rows.append(
            {
                "dataset": dataset,
                "h1": hard_row["h1"],
                "h2": hard_row["h2"],
                "mask_labels": hard_row["mask_labels"],
                "gin_baseline_acc": gin_baseline_acc,
                "gin_baseline_std": gin_baseline_std,
                "gin_mask_acc": gin_mask_acc,
                "gin_mask_std": gin_mask_std,
                "hard_wlcl_acc": float(hard_row["hard_wlcl_acc"]),
                "hard_wlcl_std": float(hard_row["hard_wlcl_std"]),
                "hard_minus_gin_baseline": float(hard_row["hard_wlcl_acc"]) - gin_baseline_acc,
                "hard_minus_gin_mask": float(hard_row["hard_wlcl_acc"]) - gin_mask_acc,
                "best_soft_wl_lr": float(soft_row["soft_wl_lr"]),
                "best_soft_equal_wlcl_acc": float(soft_row["soft_equal_wlcl_acc"]),
                "best_soft_equal_wlcl_std": float(soft_row["soft_equal_wlcl_std"]),
                "best_soft_minus_hard": float(soft_row["soft_equal_wlcl_acc"]) - float(hard_row["hard_wlcl_acc"]),
                "hard_run_dir": hard_row["run_dir"],
                "soft_run_dir": soft_row["run_dir"],
                "gin_baseline_run_dir": soft_row["gin_baseline_run_dir"],
                "gin_mask_run_dir": soft_row["gin_mask_run_dir"],
            }
        )
    write_csv(out_dir / "hard_vs_soft_comparison.csv", comparison_rows)
    write_comparison_report(out_dir / "HARD_VS_SOFT_COMPARISON.md", comparison_rows)
    print(f"Saved hard summary to {out_dir / 'hard_summary.csv'}")
    print(f"Saved comparison to {out_dir / 'hard_vs_soft_comparison.csv'}")
    print(f"Saved report to {out_dir / 'HARD_VS_SOFT_COMPARISON.md'}")


if __name__ == "__main__":
    main()
