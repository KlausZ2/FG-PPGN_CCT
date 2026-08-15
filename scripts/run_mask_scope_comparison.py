#!/usr/bin/env python3
"""Compare WL-only single mask against WL+GIN double mask on best h/mask configs."""
from __future__ import annotations

import argparse
import csv
import json
import math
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
    run_command,
    safe_name,
    write_csv,
)


FALLBACK_SOFT_LRS = {
    "MUTAG": 0.3,
    "PTC_MR": 0.03,
}

SCOPE_LABELS = {
    "wl": "single_wl_only",
    "both": "double_wl_gin",
}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_soft_lrs(path: Path, datasets: list[str]) -> dict[str, float]:
    lrs = {dataset: FALLBACK_SOFT_LRS[dataset] for dataset in datasets if dataset in FALLBACK_SOFT_LRS}
    if path.exists():
        for row in read_csv(path):
            dataset = row["dataset"]
            if dataset in datasets:
                lrs[dataset] = float(row["best_soft_wl_lr"])
    missing = [dataset for dataset in datasets if dataset not in lrs]
    if missing:
        raise RuntimeError(f"missing soft lr for datasets: {missing}")
    return lrs


def append_mask_scope_args(cmd: list[str], mask: list[int], name: str, scope: str) -> None:
    append_mask_args(cmd, mask, name)
    cmd.extend(["--node-label-mask-scope", scope])


def run_baseline_with_scope(
    args: argparse.Namespace,
    dataset: str,
    mask: list[int],
    suffix: str,
    scope: str,
    cuda_device: str | None,
) -> tuple[dict, Path]:
    name = mask_name(mask) if mask else "no_mask"
    run_name = f"{args.run_name}_{safe_name(dataset)}_baseline_{suffix}_{name}_scope_{scope}"
    cmd = command_common(args, dataset, run_name)
    cmd.extend(["--mode", "baseline"])
    append_mask_scope_args(cmd, mask, name, scope)
    run_dir = run_command(args, run_name, cmd, cuda_device)
    return load_summary_row(run_dir, "baseline"), run_dir


def run_wlcl_fold(
    args: argparse.Namespace,
    dataset: str,
    config: dict,
    match_mode: str,
    mask_scope: str,
    soft_lr: float,
    fold: int,
    cuda_device: str | None,
) -> tuple[dict, Path]:
    mask = list(config["mask"])
    name = mask_name(mask)
    scope_name = SCOPE_LABELS[mask_scope]
    lr_name = f"{float(soft_lr):.12g}".replace("-", "m").replace("+", "").replace(".", "p")
    if match_mode == "soft":
        run_name = f"{args.run_name}_{safe_name(dataset)}_soft_lr_{lr_name}_{scope_name}_fold{fold}_{name}"
    else:
        run_name = f"{args.run_name}_{safe_name(dataset)}_hard_{scope_name}_fold{fold}_{name}"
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
            match_mode,
            "--contrastive-weight",
            str(args.contrastive_weight),
        ]
    )
    if match_mode == "soft":
        cmd.extend(
            [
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
                str(soft_lr),
                "--soft-wl-temperature",
                str(args.soft_wl_temperature),
                "--soft-wl-weight-decay",
                str(args.soft_wl_weight_decay),
                "--soft-wl-device",
                args.soft_wl_device,
            ]
        )
    append_mask_scope_args(cmd, mask, name, mask_scope)
    run_dir = run_command(args, run_name, cmd, cuda_device)
    return load_summary_row(run_dir, "wlcl"), run_dir


def fold_row_from_result(
    *,
    dataset: str,
    config: dict,
    match_mode: str,
    mask_scope: str,
    soft_lr: float,
    fold: int,
    wlcl: dict,
    run_dir: Path,
) -> dict:
    return {
        "dataset": dataset,
        "h1": int(config["h1"]),
        "h2": int(config["h2"]),
        "mask_labels": json.dumps(list(config["mask"])),
        "mask_scope": mask_scope,
        "scope_label": SCOPE_LABELS[mask_scope],
        "wl_node_label_mask": wlcl.get("wl_node_label_mask", ""),
        "gin_node_label_mask": wlcl.get("gin_node_label_mask", ""),
        "match_mode": match_mode,
        "soft_wl_lr": float(soft_lr) if match_mode == "soft" else "",
        "fold": int(fold),
        "fold_test_acc": float(wlcl["test_acc_mean"]),
        "fold_val_acc": float(wlcl["val_acc_mean"]),
        "selected_graphs": int(wlcl["selected_graphs"]),
        "max_nodes_selected": int(wlcl["max_nodes_selected"]),
        "train_seconds": float(wlcl["train_seconds"]),
        "run_dir": str(run_dir),
    }


def aggregate_rows(
    fold_rows: list[dict],
    *,
    cv_folds: int,
    baselines: dict[str, dict],
    baseline_dirs: dict[str, dict[str, str]],
) -> list[dict]:
    rows: list[dict] = []
    keys = sorted({(row["dataset"], row["match_mode"], row["mask_scope"]) for row in fold_rows})
    for dataset, match_mode, mask_scope in keys:
        group = [
            row
            for row in fold_rows
            if row["dataset"] == dataset and row["match_mode"] == match_mode and row["mask_scope"] == mask_scope
        ]
        if len({int(row["fold"]) for row in group}) < cv_folds:
            continue
        group.sort(key=lambda row: int(row["fold"]))
        tests = np.asarray([float(row["fold_test_acc"]) for row in group], dtype=float)
        vals = np.asarray([float(row["fold_val_acc"]) for row in group], dtype=float)
        first = group[0]
        no_mask = baselines[dataset]["no_mask"]
        gin_mask = baselines[dataset]["gin_mask"]
        row = {
            "dataset": dataset,
            "h1": int(first["h1"]),
            "h2": int(first["h2"]),
            "mask_labels": first["mask_labels"],
            "mask_scope": mask_scope,
            "scope_label": first["scope_label"],
            "wl_node_label_mask": first["wl_node_label_mask"],
            "gin_node_label_mask": first["gin_node_label_mask"],
            "match_mode": match_mode,
            "soft_wl_lr": first["soft_wl_lr"],
            "wlcl_acc": float(np.mean(tests)),
            "wlcl_std": float(np.std(tests)),
            "wlcl_val_acc_mean": float(np.mean(vals)),
            "wlcl_val_acc_std": float(np.std(vals)),
            "gin_no_mask_acc": float(no_mask["test_acc_mean"]),
            "gin_no_mask_std": float(no_mask["test_acc_std"]),
            "gin_mask_acc": float(gin_mask["test_acc_mean"]),
            "gin_mask_std": float(gin_mask["test_acc_std"]),
            "wlcl_minus_gin_no_mask": float(np.mean(tests)) - float(no_mask["test_acc_mean"]),
            "wlcl_minus_gin_mask": float(np.mean(tests)) - float(gin_mask["test_acc_mean"]),
            "folds": len(group),
            "selected_graphs": int(first["selected_graphs"]),
            "max_nodes_selected": int(first["max_nodes_selected"]),
            "train_seconds": float(np.sum([float(row["train_seconds"]) for row in group])),
            "run_dir": ";".join(row["run_dir"] for row in group),
            "gin_no_mask_run_dir": baseline_dirs[dataset]["no_mask"],
            "gin_mask_run_dir": baseline_dirs[dataset]["gin_mask"],
        }
        rows.append(row)
    rows.sort(key=lambda row: (row["dataset"], row["match_mode"], row["mask_scope"]))
    return rows


def comparison_rows(summary_rows: list[dict]) -> list[dict]:
    rows: list[dict] = []
    by_key = {(row["dataset"], row["match_mode"], row["mask_scope"]): row for row in summary_rows}
    for dataset, match_mode in sorted({(row["dataset"], row["match_mode"]) for row in summary_rows}):
        single = by_key.get((dataset, match_mode, "wl"))
        double = by_key.get((dataset, match_mode, "both"))
        if single is None or double is None:
            continue
        rows.append(
            {
                "dataset": dataset,
                "match_mode": match_mode,
                "h1": single["h1"],
                "h2": single["h2"],
                "mask_labels": single["mask_labels"],
                "soft_wl_lr": single["soft_wl_lr"],
                "gin_no_mask_acc": single["gin_no_mask_acc"],
                "gin_mask_acc": single["gin_mask_acc"],
                "single_wl_only_acc": single["wlcl_acc"],
                "single_wl_only_std": single["wlcl_std"],
                "double_wl_gin_acc": double["wlcl_acc"],
                "double_wl_gin_std": double["wlcl_std"],
                "single_minus_double": float(single["wlcl_acc"]) - float(double["wlcl_acc"]),
                "single_minus_gin_no_mask": single["wlcl_minus_gin_no_mask"],
                "double_minus_gin_mask": double["wlcl_minus_gin_mask"],
            }
        )
    return rows


def write_report(path: Path, rows: list[dict], comparisons: list[dict]) -> None:
    lines = [
        "# Single Mask vs Double Mask",
        "",
        "`single_wl_only` masks node labels only when building WL kernels/contrastive targets. "
        "`double_wl_gin` masks both WL kernels/contrastive targets and GIN input features.",
        "",
        "## Comparison",
        "",
        "| Dataset | Match | h1 | h2 | Mask | Soft lr | GIN | GIN+mask | Single mask | Double mask | Single - Double |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparisons:
        soft_lr = row["soft_wl_lr"]
        soft_lr_text = "" if soft_lr == "" else f"{float(soft_lr):.5g}"
        lines.append(
            f"| {row['dataset']} | {row['match_mode']} | {row['h1']} | {row['h2']} | {row['mask_labels']} | "
            f"{soft_lr_text} | {float(row['gin_no_mask_acc']):.4f} | {float(row['gin_mask_acc']):.4f} | "
            f"{float(row['single_wl_only_acc']):.4f} +/- {float(row['single_wl_only_std']):.4f} | "
            f"{float(row['double_wl_gin_acc']):.4f} +/- {float(row['double_wl_gin_std']):.4f} | "
            f"{float(row['single_minus_double']):+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Full Summary",
            "",
            "| Dataset | Match | Scope | WL mask | GIN mask | Acc | Val |",
            "|---|---|---|---|---|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['match_mode']} | {row['scope_label']} | "
            f"{row['wl_node_label_mask']} | {row['gin_node_label_mask']} | "
            f"{float(row['wlcl_acc']):.4f} +/- {float(row['wlcl_std']):.4f} | "
            f"{float(row['wlcl_val_acc_mean']):.4f} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--results-dir", type=Path, default=Path("results/gin_gine_wl"))
    parser.add_argument("--best-summary", type=Path, default=Path("results/gin_gine_wl/soft_best_h_previous_masks_5fold_50ep/soft_best_h_mask_summary.csv"))
    parser.add_argument("--soft-lr-summary", type=Path, default=Path("results/gin_gine_wl/soft_equal_init_best_h_mask_lr_sweep_fold_parallel_5fold_50ep/soft_equal_init_lr_summary.csv"))
    parser.add_argument("--run-name", type=str, default="mask_scope_comparison_best_h_5fold_50ep")
    parser.add_argument("--datasets", nargs="*", default=["MUTAG", "PTC_MR"])
    parser.add_argument("--match-modes", nargs="*", choices=["soft", "hard"], default=["soft", "hard"])
    parser.add_argument("--mask-scopes", nargs="*", choices=["wl", "both"], default=["wl", "both"])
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
    parser.add_argument("--workers", type=int, default=40)
    parser.add_argument("--cuda-devices", type=str, default="")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.repo_root = args.repo_root.resolve()
    args.results_dir = (args.repo_root / args.results_dir).resolve()
    args.best_summary = (args.repo_root / args.best_summary).resolve()
    args.soft_lr_summary = (args.repo_root / args.soft_lr_summary).resolve()
    args.train_script = args.repo_root / "scripts" / "train_gin_gine_wl_node_labels.py"
    out_dir = args.results_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = load_best_configs(args.best_summary, args.datasets)
    soft_lrs = load_soft_lrs(args.soft_lr_summary, args.datasets)
    cuda_devices = parse_cuda_devices(args.cuda_devices)
    baseline_device = cuda_devices[0] if cuda_devices else None

    baselines: dict[str, dict] = {}
    baseline_dirs: dict[str, dict[str, str]] = {}
    for dataset in args.datasets:
        mask = list(configs[dataset]["mask"])
        print(f"{dataset}: baseline no-mask and GIN-mask", flush=True)
        no_mask, no_mask_dir = run_baseline_with_scope(args, dataset, [], "no_mask", "both", baseline_device)
        gin_mask, gin_mask_dir = run_baseline_with_scope(args, dataset, mask, "gin_mask", "gin", baseline_device)
        baselines[dataset] = {"no_mask": no_mask, "gin_mask": gin_mask}
        baseline_dirs[dataset] = {"no_mask": str(no_mask_dir), "gin_mask": str(gin_mask_dir)}

    tasks: list[tuple[str, str, str, float, int, str | None]] = []
    for dataset in args.datasets:
        for match_mode in args.match_modes:
            for mask_scope in args.mask_scopes:
                for fold in range(args.cv_folds):
                    idx = len(tasks)
                    cuda_device = cuda_devices[idx % len(cuda_devices)] if cuda_devices else None
                    tasks.append((dataset, match_mode, mask_scope, soft_lrs[dataset], fold, cuda_device))

    max_workers = max(1, min(int(args.workers), len(tasks)))
    print(
        f"Submitting {len(tasks)} mask-scope fold jobs with {max_workers} workers; "
        f"threads/job={args.threads}; cuda_devices={cuda_devices or ['inherited']}",
        flush=True,
    )

    fold_rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for dataset, match_mode, mask_scope, soft_lr, fold, cuda_device in tasks:
            future = executor.submit(
                run_wlcl_fold,
                args,
                dataset,
                configs[dataset],
                match_mode,
                mask_scope,
                soft_lr,
                fold,
                cuda_device,
            )
            futures[future] = (dataset, match_mode, mask_scope, soft_lr, fold, cuda_device)
        for future in as_completed(futures):
            dataset, match_mode, mask_scope, soft_lr, fold, cuda_device = futures[future]
            print(f"collect {dataset} {match_mode} scope={mask_scope} fold={fold} cuda={cuda_device}", flush=True)
            wlcl, run_dir = future.result()
            fold_rows.append(
                fold_row_from_result(
                    dataset=dataset,
                    config=configs[dataset],
                    match_mode=match_mode,
                    mask_scope=mask_scope,
                    soft_lr=soft_lr,
                    fold=fold,
                    wlcl=wlcl,
                    run_dir=run_dir,
                )
            )
            fold_rows.sort(key=lambda row: (row["dataset"], row["match_mode"], row["mask_scope"], int(row["fold"])))
            write_csv(out_dir / "mask_scope_fold_results.partial.csv", fold_rows)
            current_summary = aggregate_rows(
                fold_rows,
                cv_folds=args.cv_folds,
                baselines=baselines,
                baseline_dirs=baseline_dirs,
            )
            if current_summary:
                write_csv(out_dir / "mask_scope_summary.partial.csv", current_summary)
                write_csv(out_dir / "mask_scope_comparison.partial.csv", comparison_rows(current_summary))

    summary_rows = aggregate_rows(
        fold_rows,
        cv_folds=args.cv_folds,
        baselines=baselines,
        baseline_dirs=baseline_dirs,
    )
    comparisons = comparison_rows(summary_rows)
    write_csv(out_dir / "mask_scope_fold_results.csv", fold_rows)
    write_csv(out_dir / "mask_scope_summary.csv", summary_rows)
    write_csv(out_dir / "mask_scope_comparison.csv", comparisons)
    (out_dir / "mask_scope_fold_results.json").write_text(json.dumps(fold_rows, indent=2), encoding="utf-8")
    (out_dir / "mask_scope_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    (out_dir / "best_configs.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")
    (out_dir / "soft_lrs.json").write_text(json.dumps(soft_lrs, indent=2), encoding="utf-8")
    write_report(out_dir / "MASK_SCOPE_COMPARISON_REPORT.md", summary_rows, comparisons)
    print(f"Saved fold results to {out_dir / 'mask_scope_fold_results.csv'}")
    print(f"Saved summary to {out_dir / 'mask_scope_summary.csv'}")
    print(f"Saved comparison to {out_dir / 'mask_scope_comparison.csv'}")
    print(f"Saved report to {out_dir / 'MASK_SCOPE_COMPARISON_REPORT.md'}")


if __name__ == "__main__":
    main()
