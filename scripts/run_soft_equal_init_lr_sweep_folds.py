#!/usr/bin/env python3
"""Run equal-init Soft-WL embedding-lr sweep with CV folds split across workers."""
from __future__ import annotations

import argparse
import csv
import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from run_soft_equal_init_lr_sweep import (
    DEFAULT_SOFT_WL_LRS,
    append_mask_args,
    command_common,
    format_float,
    load_best_configs,
    load_summary_row,
    mask_name,
    parse_cuda_devices,
    run_baseline,
    run_command,
    safe_name,
    soft_order_value,
    summarize,
    write_csv,
    write_report,
)


def lr_name(lr: float) -> str:
    return f"{float(lr):.12g}".replace("-", "m").replace("+", "").replace(".", "p")


def run_soft_wlcl_fold(
    args: argparse.Namespace,
    dataset: str,
    config: dict,
    lr: float,
    fold: int,
    cuda_device: str | None,
) -> tuple[dict, Path, dict]:
    mask = list(config["mask"])
    name = mask_name(mask)
    run_name = f"{args.run_name}_{safe_name(dataset)}_soft_equal_lr_{lr_name(lr)}_fold{fold}_{name}"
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
            "soft",
            "--soft-wl-init-mode",
            args.soft_wl_init_mode,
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
            "--soft-wl-lr",
            str(lr),
            "--soft-wl-temperature",
            str(args.soft_wl_temperature),
            "--soft-wl-weight-decay",
            str(args.soft_wl_weight_decay),
            "--soft-wl-device",
            args.soft_wl_device,
            "--contrastive-weight",
            str(args.contrastive_weight),
        ]
    )
    append_mask_args(cmd, mask, name)
    run_dir = run_command(args, run_name, cmd, cuda_device)
    metadata_path = run_dir / f"wl_{safe_name(dataset)}.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return load_summary_row(run_dir, "wlcl"), run_dir, metadata


def fold_row_from_result(
    *,
    dataset: str,
    config: dict,
    lr: float,
    fold: int,
    wlcl: dict,
    run_dir: Path,
    metadata: dict,
) -> dict:
    mask = list(config["mask"])
    return {
        "dataset": dataset,
        "h1": int(config["h1"]),
        "h2": int(config["h2"]),
        "mask_labels": json.dumps(mask),
        "soft_wl_init_mode": metadata.get("soft_wl", {}).get("init_mode", ""),
        "soft_wl_lr": float(lr),
        "fold": int(fold),
        "fold_test_acc": float(wlcl["test_acc_mean"]),
        "fold_val_acc": float(wlcl["val_acc_mean"]),
        "selected_graphs": int(wlcl["selected_graphs"]),
        "max_nodes_selected": int(wlcl["max_nodes_selected"]),
        "train_seconds": float(wlcl["train_seconds"]),
        "soft_wl_order1_num_colors": int(soft_order_value(metadata, 1, "num_colors", 0)),
        "soft_wl_order2_num_colors": int(soft_order_value(metadata, 2, "num_colors", 0)),
        "soft_wl_order1_final_loss": float(soft_order_value(metadata, 1, "final_loss", math.nan)),
        "soft_wl_order2_final_loss": float(soft_order_value(metadata, 2, "final_loss", math.nan)),
        "soft_wl_order1_seconds": float(soft_order_value(metadata, 1, "seconds", math.nan)),
        "soft_wl_order2_seconds": float(soft_order_value(metadata, 2, "seconds", math.nan)),
        "run_dir": str(run_dir),
    }


def aggregate_fold_rows(
    fold_rows: list[dict],
    *,
    cv_folds: int,
    baselines: dict[str, dict],
    baseline_dirs: dict[str, dict[str, str]],
) -> list[dict]:
    rows: list[dict] = []
    keys = sorted({(row["dataset"], float(row["soft_wl_lr"])) for row in fold_rows})
    for dataset, lr in keys:
        group = [
            row
            for row in fold_rows
            if row["dataset"] == dataset and abs(float(row["soft_wl_lr"]) - lr) < 1.0e-15
        ]
        if len({int(row["fold"]) for row in group}) < cv_folds:
            continue
        group.sort(key=lambda row: int(row["fold"]))
        first = group[0]
        tests = np.asarray([float(row["fold_test_acc"]) for row in group], dtype=float)
        vals = np.asarray([float(row["fold_val_acc"]) for row in group], dtype=float)
        train_seconds = float(np.sum([float(row["train_seconds"]) for row in group]))
        order1_loss = float(np.mean([float(row["soft_wl_order1_final_loss"]) for row in group]))
        order2_loss = float(np.mean([float(row["soft_wl_order2_final_loss"]) for row in group]))
        baseline_no_mask = baselines[dataset]["no_mask"]
        baseline_mask = baselines[dataset]["mask"]
        row = {
            "dataset": dataset,
            "h1": int(first["h1"]),
            "h2": int(first["h2"]),
            "mask_labels": first["mask_labels"],
            "soft_wl_init_mode": first["soft_wl_init_mode"],
            "soft_wl_lr": float(lr),
            "gin_baseline_acc": float(baseline_no_mask["test_acc_mean"]),
            "gin_baseline_std": float(baseline_no_mask["test_acc_std"]),
            "gin_mask_acc": float(baseline_mask["test_acc_mean"]),
            "gin_mask_std": float(baseline_mask["test_acc_std"]),
            "soft_equal_wlcl_acc": float(np.mean(tests)),
            "soft_equal_wlcl_std": float(np.std(tests)),
            "soft_equal_minus_gin_baseline": float(np.mean(tests)) - float(baseline_no_mask["test_acc_mean"]),
            "soft_equal_minus_gin_mask": float(np.mean(tests)) - float(baseline_mask["test_acc_mean"]),
            "selected_graphs": int(first["selected_graphs"]),
            "max_nodes_selected": int(first["max_nodes_selected"]),
            "train_seconds": train_seconds,
            "soft_wl_order1_num_colors": int(first["soft_wl_order1_num_colors"]),
            "soft_wl_order2_num_colors": int(first["soft_wl_order2_num_colors"]),
            "soft_wl_order1_final_loss": order1_loss,
            "soft_wl_order2_final_loss": order2_loss,
            "soft_wl_order1_seconds": float(np.mean([float(row["soft_wl_order1_seconds"]) for row in group])),
            "soft_wl_order2_seconds": float(np.mean([float(row["soft_wl_order2_seconds"]) for row in group])),
            "run_dir": ";".join(row["run_dir"] for row in group),
            "gin_baseline_run_dir": baseline_dirs[dataset]["no_mask"],
            "gin_mask_run_dir": baseline_dirs[dataset]["mask"],
            "fold_val_acc_mean": float(np.mean(vals)),
            "fold_val_acc_std": float(np.std(vals)),
        }
        rows.append(row)
    rows.sort(key=lambda item: (item["dataset"], float(item["soft_wl_lr"])))
    return rows


def write_fold_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--results-dir", type=Path, default=Path("results/gin_gine_wl"))
    parser.add_argument("--best-summary", type=Path, default=Path("results/gin_gine_wl/soft_best_h_previous_masks_5fold_50ep/soft_best_h_mask_summary.csv"))
    parser.add_argument("--run-name", type=str, default="soft_equal_init_best_h_mask_lr_sweep_fold_parallel_5fold_50ep")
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
    parser.add_argument("--soft-wl-lrs", nargs="*", type=float, default=DEFAULT_SOFT_WL_LRS)
    parser.add_argument("--soft-wl-init-mode", choices=["equal", "normal", "simplex", "orthogonal"], default="normal")
    parser.add_argument("--soft-wl-dim", type=int, default=128)
    parser.add_argument("--soft-wl-epochs", type=int, default=5)
    parser.add_argument("--soft-wl-samples-per-graph", type=int, default=64)
    parser.add_argument("--soft-wl-negatives", type=int, default=5)
    parser.add_argument("--soft-wl-batch-size", type=int, default=65536)
    parser.add_argument("--soft-wl-temperature", type=float, default=1.0)
    parser.add_argument("--soft-wl-weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--soft-wl-device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--contrastive-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--cuda-devices", type=str, default="")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.repo_root = args.repo_root.resolve()
    args.results_dir = (args.repo_root / args.results_dir).resolve()
    args.best_summary = (args.repo_root / args.best_summary).resolve()
    args.train_script = args.repo_root / "scripts" / "train_gin_gine_wl_node_labels.py"
    parent_dir = args.results_dir / args.run_name
    parent_dir.mkdir(parents=True, exist_ok=True)

    configs = load_best_configs(args.best_summary, args.datasets)
    cuda_devices = parse_cuda_devices(args.cuda_devices)
    baseline_device = cuda_devices[0] if cuda_devices else None
    baselines: dict[str, dict] = {}
    baseline_dirs: dict[str, dict[str, str]] = {}
    for dataset in args.datasets:
        config = configs[dataset]
        mask = list(config["mask"])
        print(f"{dataset}: baseline no-mask and best-mask", flush=True)
        baseline_no_mask, baseline_no_mask_dir = run_baseline(args, dataset, [], "no_mask", baseline_device)
        baseline_mask, baseline_mask_dir = run_baseline(args, dataset, mask, "best_mask", baseline_device)
        baselines[dataset] = {"no_mask": baseline_no_mask, "mask": baseline_mask}
        baseline_dirs[dataset] = {
            "no_mask": str(baseline_no_mask_dir),
            "mask": str(baseline_mask_dir),
        }

    tasks: list[tuple[str, float, int, str | None]] = []
    for dataset in args.datasets:
        for lr in args.soft_wl_lrs:
            for fold in range(args.cv_folds):
                idx = len(tasks)
                cuda_device = cuda_devices[idx % len(cuda_devices)] if cuda_devices else None
                tasks.append((dataset, float(lr), int(fold), cuda_device))

    max_workers = max(1, min(int(args.workers), len(tasks)))
    print(
        f"Submitting {len(tasks)} fold jobs with {max_workers} workers; "
        f"threads/job={args.threads}; cuda_devices={cuda_devices or ['inherited']}",
        flush=True,
    )

    fold_rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for dataset, lr, fold, cuda_device in tasks:
            config = configs[dataset]
            future = executor.submit(run_soft_wlcl_fold, args, dataset, config, lr, fold, cuda_device)
            futures[future] = (dataset, lr, fold, cuda_device)
        for future in as_completed(futures):
            dataset, lr, fold, cuda_device = futures[future]
            print(f"collect {dataset} lr={lr:g} fold={fold} cuda={cuda_device}", flush=True)
            wlcl, run_dir, metadata = future.result()
            fold_rows.append(
                fold_row_from_result(
                    dataset=dataset,
                    config=configs[dataset],
                    lr=lr,
                    fold=fold,
                    wlcl=wlcl,
                    run_dir=run_dir,
                    metadata=metadata,
                )
            )
            fold_rows.sort(key=lambda row: (row["dataset"], float(row["soft_wl_lr"]), int(row["fold"])))
            write_fold_csv(parent_dir / "soft_equal_init_lr_fold_results.partial.csv", fold_rows)
            aggregate_rows = aggregate_fold_rows(
                fold_rows,
                cv_folds=args.cv_folds,
                baselines=baselines,
                baseline_dirs=baseline_dirs,
            )
            if aggregate_rows:
                write_csv(parent_dir / "soft_equal_init_lr_results.partial.csv", aggregate_rows)
                write_csv(parent_dir / "soft_equal_init_lr_summary.partial.csv", summarize(aggregate_rows))

    aggregate_rows = aggregate_fold_rows(
        fold_rows,
        cv_folds=args.cv_folds,
        baselines=baselines,
        baseline_dirs=baseline_dirs,
    )
    summaries = summarize(aggregate_rows)
    write_fold_csv(parent_dir / "soft_equal_init_lr_fold_results.csv", fold_rows)
    write_csv(parent_dir / "soft_equal_init_lr_results.csv", aggregate_rows)
    write_csv(parent_dir / "soft_equal_init_lr_summary.csv", summaries)
    (parent_dir / "soft_equal_init_lr_fold_results.json").write_text(json.dumps(fold_rows, indent=2), encoding="utf-8")
    (parent_dir / "soft_equal_init_lr_results.json").write_text(json.dumps(aggregate_rows, indent=2), encoding="utf-8")
    (parent_dir / "best_configs.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")
    write_report(parent_dir / "SOFT_EQUAL_INIT_LR_SWEEP_REPORT.md", args, aggregate_rows, summaries)
    print(f"Saved fold results to {parent_dir / 'soft_equal_init_lr_fold_results.csv'}")
    print(f"Saved results to {parent_dir / 'soft_equal_init_lr_results.csv'}")
    print(f"Saved summary to {parent_dir / 'soft_equal_init_lr_summary.csv'}")
    print(f"Saved report to {parent_dir / 'SOFT_EQUAL_INIT_LR_SWEEP_REPORT.md'}")


if __name__ == "__main__":
    main()
