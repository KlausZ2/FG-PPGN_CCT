#!/usr/bin/env python3
"""Run exhaustive all-positive-pair PPMI sweeps on the fixed seven datasets."""
from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "context_aware_wl/run_ppmi_context_aware_gnn.py"
ANALYZER = ROOT / "scripts/analyze_ppmi_context_experiment.py"
DEFAULT_DATASETS = [
    "MUTAG",
    "PTC_MR",
    "ENZYMES",
    "IMDB-BINARY",
    "COX2",
    "PROTEINS",
    "NCI1",
]

DEFAULT_CONFIG = ROOT / "configs/ppmi_gin_learned_all7.csv"
DEFAULT_NEGATIVE_CONFIG = ROOT / "configs/ca_gnn_genaug_negative.json"


def dataset_slug(name: str) -> str:
    return name.lower().replace("-", "_")


def threshold_slug(value: float) -> str:
    return f"{float(value):g}".replace("-", "m").replace(".", "p")


@dataclass(frozen=True)
class Task:
    dataset: str
    threshold: float
    run_name: str


def write_csv(path: Path, rows: list[dict]) -> None:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.0, 0.5, 1.0, 2.0])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-protocol", choices=["nested", "paper"], default="nested")
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--cuda-devices", nargs="+", default=["0", "5"])
    parser.add_argument("--prefix", default="ppmi_exhaustive")
    parser.add_argument("--control-prefix", default="ppmi_full")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "context_aware_wl/runs")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=ROOT / "context_aware_wl/cache/ppmi_pairs",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "context_aware_wl/ppmi_exhaustive_analysis",
    )
    parser.add_argument(
        "--best-config-csv",
        type=Path,
        default=DEFAULT_CONFIG,
    )
    parser.add_argument(
        "--per-dataset-negative-config",
        type=Path,
        default=DEFAULT_NEGATIVE_CONFIG,
    )
    parser.add_argument(
        "--disable-generative-negative-sampling",
        action="store_true",
        help="Disable both semantic LCB sampling and node-addition generative negatives.",
    )
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--no-analysis", action="store_true")
    args = parser.parse_args()
    args.datasets = [value.upper() for value in args.datasets]
    args.thresholds = sorted(set(float(value) for value in args.thresholds))
    if any(value < 0 for value in args.thresholds):
        raise ValueError("thresholds must be non-negative")
    if args.jobs <= 0:
        raise ValueError("jobs must be positive")
    return args


def task_command(args: argparse.Namespace, task: Task) -> list[str]:
    command = [
        sys.executable,
        str(RUNNER),
        "--datasets",
        task.dataset,
        "--base-objective",
        "ppmi",
        "--positive-pair-mode",
        "exhaustive",
        "--ppmi-threshold",
        str(task.threshold),
        "--ppmi-cache-dir",
        str(args.cache_dir),
        "--context-base-mode",
        "cooccur",
        "--best-gnn-config-csv",
        str(args.best_config_csv),
        "--epochs",
        str(args.epochs),
        "--cv-folds",
        str(args.cv_folds),
        "--cv-protocol",
        args.cv_protocol,
        "--seed",
        str(args.seed),
        "--soft-wl-device",
        "cuda",
        "--runs-dir",
        str(args.runs_dir),
        "--run-name",
        task.run_name,
    ]
    if not args.disable_generative_negative_sampling:
        command.extend(
            [
                "--negative-schemes",
                "contextual_infonce_lcb_sparse_consistent",
                "node_addition_hard_negative",
                "--per-dataset-negative-config",
                str(args.per_dataset_negative_config),
                "--node-add-edge-ratio",
                "0.20",
                "--node-add-candidates",
                "4",
                "--node-add-hard-negative-weight",
                "0.05",
                "--node-add-class-label-bias",
                "0.8",
                "--node-add-informative-threshold",
                "0.05",
                "--node-add-wl-iterations",
                "3",
                "--node-add-wl2-iterations",
                "1",
                "--node-add-max-wl-candidates-per-anchor",
                "1",
                "--node-add-min-embedding-similarity",
                "0.8",
                "--node-add-min-wl-dissimilarity",
                "0.5",
                "--node-add-negative-margin",
                "0.2",
                "--node-add-temperature",
                "0.1",
                "--node-add-validation-gradient-alignment",
                "--node-add-validation-gradient-threshold",
                "-0.10",
                "--node-add-validation-gradient-scope",
                "encoder",
            ]
        )
    return command


def read_single_row(run_dir: Path) -> dict:
    rows = json.loads((run_dir / "context_aware_gnn_rows.json").read_text(encoding="utf-8"))
    if len(rows) != 1:
        raise RuntimeError(f"expected one result row in {run_dir}; got {len(rows)}")
    return rows[0]


def analyze(args: argparse.Namespace) -> None:
    combined_performance: list[dict] = []
    summary_rows: list[dict] = []
    pair_retention_rows: list[dict] = []
    for threshold in args.thresholds:
        threshold_name = threshold_slug(threshold)
        threshold_out = args.out_dir / f"threshold_{threshold_name}"
        ppmi_template = str(
            args.runs_dir
            / f"{args.prefix}_t{threshold_name}_{{slug}}"
        )
        control_template = str(
            args.runs_dir
            / f"{args.control_prefix}_{{slug}}_cooccur_ref"
        )
        subprocess.run(
            [
                sys.executable,
                str(ANALYZER),
                "--datasets",
                *args.datasets,
                "--out-dir",
                str(threshold_out),
                "--cooccur-run-template",
                control_template,
                "--ppmi-run-template",
                ppmi_template,
                "--skip-pair-diagnostics",
            ],
            cwd=ROOT,
            check=True,
        )
        with (threshold_out / "ppmi_class_performance.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            for row in csv.DictReader(handle):
                combined_performance.append({"ppmi_threshold": threshold, **row})

        for dataset in args.datasets:
            dataset_name = dataset_slug(dataset)
            control = read_single_row(
                args.runs_dir / f"{args.control_prefix}_{dataset_name}_cooccur_ref"
            )
            exhaustive_run_dir = (
                args.runs_dir / f"{args.prefix}_t{threshold_name}_{dataset_name}"
            )
            exhaustive = read_single_row(exhaustive_run_dir)
            summary_rows.append(
                {
                    "dataset": dataset,
                    "ppmi_threshold": threshold,
                    "cooccur_test_acc_mean": float(control["test_acc_mean"]),
                    "cooccur_test_acc_std": float(control["test_acc_std"]),
                    "exhaustive_test_acc_mean": float(exhaustive["test_acc_mean"]),
                    "exhaustive_test_acc_std": float(exhaustive["test_acc_std"]),
                    "delta_test_acc": float(exhaustive["test_acc_mean"])
                    - float(control["test_acc_mean"]),
                    "cooccur_val_acc_mean": float(control["val_acc_mean"]),
                    "exhaustive_val_acc_mean": float(exhaustive["val_acc_mean"]),
                    "delta_val_acc": float(exhaustive["val_acc_mean"])
                    - float(control["val_acc_mean"]),
                }
            )
            context_paths = list(exhaustive_run_dir.glob("*/*context_info.json"))
            if len(context_paths) != 1:
                raise RuntimeError(
                    f"expected one context-info file in {exhaustive_run_dir}; "
                    f"got {len(context_paths)}"
                )
            context = json.loads(context_paths[0].read_text(encoding="utf-8"))
            for bank_id in ("1", "2"):
                metadata = context[bank_id]["base_metadata"]
                active = int(metadata["threshold_active_unordered_pairs"])
                epochs = int(metadata["epochs"])
                processed = int(metadata["positive_pairs_processed_total"])
                if processed != active * epochs:
                    raise RuntimeError(
                        f"incomplete exhaustive visit count in {context_paths[0]} "
                        f"bank {bank_id}: {processed} != {active} * {epochs}"
                    )
                supported = int(metadata["all_supported_unordered_pairs"])
                positive = int(metadata["all_positive_ppmi_unordered_pairs"])
                pair_retention_rows.append(
                    {
                        "dataset": dataset,
                        "ppmi_threshold": threshold,
                        "feature_bank": context[f"feature_bank_{bank_id}"],
                        "num_colors": int(metadata["num_colors"]),
                        "all_supported_unordered_pairs": supported,
                        "all_positive_ppmi_unordered_pairs": positive,
                        "threshold_active_unordered_pairs": active,
                        "positive_fraction_of_supported": (
                            float(positive / supported) if supported else 0.0
                        ),
                        "threshold_active_fraction_of_positive": (
                            float(active / positive) if positive else 0.0
                        ),
                        "threshold_active_fraction_of_supported": (
                            float(active / supported) if supported else 0.0
                        ),
                        "color_pretrain_epochs": epochs,
                        "positive_pairs_processed_total": processed,
                        "visit_count_audit_passed": True,
                    }
                )
    write_csv(args.out_dir / "exhaustive_threshold_summary.csv", summary_rows)
    write_csv(args.out_dir / "exhaustive_class_performance.csv", combined_performance)
    write_csv(args.out_dir / "exhaustive_pair_retention.csv", pair_retention_rows)
    (args.out_dir / "exhaustive_threshold_summary.json").write_text(
        json.dumps(summary_rows, indent=2), encoding="utf-8"
    )
    (args.out_dir / "exhaustive_pair_retention.json").write_text(
        json.dumps(pair_retention_rows, indent=2), encoding="utf-8"
    )

    threshold_rows: list[dict] = []
    for threshold in args.thresholds:
        rows = [row for row in summary_rows if row["ppmi_threshold"] == threshold]
        threshold_rows.append(
            {
                "ppmi_threshold": threshold,
                "datasets": len(rows),
                "macro_cooccur_test_acc": float(
                    np.mean([row["cooccur_test_acc_mean"] for row in rows])
                ),
                "macro_exhaustive_test_acc": float(
                    np.mean([row["exhaustive_test_acc_mean"] for row in rows])
                ),
                "macro_delta_test_acc": float(
                    np.mean([row["delta_test_acc"] for row in rows])
                ),
                "macro_cooccur_val_acc": float(
                    np.mean([row["cooccur_val_acc_mean"] for row in rows])
                ),
                "macro_exhaustive_val_acc": float(
                    np.mean([row["exhaustive_val_acc_mean"] for row in rows])
                ),
                "macro_delta_val_acc": float(
                    np.mean([row["delta_val_acc"] for row in rows])
                ),
                "test_wins": int(sum(row["delta_test_acc"] > 0 for row in rows)),
                "test_ties": int(sum(abs(row["delta_test_acc"]) < 1.0e-12 for row in rows)),
            }
        )
    write_csv(args.out_dir / "exhaustive_threshold_macro_summary.csv", threshold_rows)

    selected_shared = max(
        threshold_rows,
        key=lambda row: (row["macro_exhaustive_val_acc"], -row["ppmi_threshold"]),
    )
    dataset_selected: list[dict] = []
    for dataset in args.datasets:
        candidates = [row for row in summary_rows if row["dataset"] == dataset]
        selected = max(
            candidates,
            key=lambda row: (row["exhaustive_val_acc_mean"], -row["ppmi_threshold"]),
        )
        dataset_selected.append(selected)
    write_csv(args.out_dir / "exhaustive_validation_selected_by_dataset.csv", dataset_selected)

    lines = [
        "# Exhaustive PPMI Threshold Sweep",
        "",
        "Every unique unordered color pair above the stated PPMI threshold is visited once per color-pretraining epoch. Negative sampling and all downstream CA-GNN settings remain fixed.",
        "",
        "## Shared Thresholds",
        "",
        "| PPMI threshold (bits) | Macro val | Delta val | Macro test | Delta test | Test wins / datasets |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in threshold_rows:
        lines.append(
            f"| {row['ppmi_threshold']:g} | {row['macro_exhaustive_val_acc']:.4f} | "
            f"{row['macro_delta_val_acc']:+.4f} | {row['macro_exhaustive_test_acc']:.4f} | "
            f"{row['macro_delta_test_acc']:+.4f} | {row['test_wins']}/{row['datasets']} |"
        )
    lines.extend(
        [
            "",
            f"The validation-selected shared threshold is **{selected_shared['ppmi_threshold']:g} bits**. Its test result is reported without using test accuracy for selection.",
            "",
            "## Per-Dataset Validation Selection",
            "",
            "| Dataset | Selected threshold | Cooccur test | Exhaustive test | Delta test | Cooccur val | Exhaustive val |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in dataset_selected:
        lines.append(
            f"| {row['dataset']} | {row['ppmi_threshold']:g} | "
            f"{row['cooccur_test_acc_mean']:.4f} | {row['exhaustive_test_acc_mean']:.4f} | "
            f"{row['delta_test_acc']:+.4f} | {row['cooccur_val_acc_mean']:.4f} | "
            f"{row['exhaustive_val_acc_mean']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Per-class precision, recall, F1, and paired gained/lost predictions for every threshold are in `exhaustive_class_performance.csv`.",
        ]
    )
    (args.out_dir / "PPMI_EXHAUSTIVE_THRESHOLD_RESULTS.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = args.out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "experiment_args.json").write_text(
        json.dumps(vars(args), indent=2, default=str), encoding="utf-8"
    )

    # Threshold-major ordering makes the first pass build caches for different
    # datasets in parallel; later thresholds reuse those memory-mapped tables.
    tasks = [
        Task(
            dataset=dataset,
            threshold=threshold,
            run_name=(
                f"{args.prefix}_t{threshold_slug(threshold)}_{dataset_slug(dataset)}"
            ),
        )
        for threshold in args.thresholds
        for dataset in args.datasets
    ]
    devices: queue.Queue[str] = queue.Queue()
    for index in range(args.jobs):
        devices.put(args.cuda_devices[index % len(args.cuda_devices)])

    def execute(task: Task) -> dict:
        expected = args.runs_dir / task.run_name / "context_aware_gnn_rows.json"
        if args.skip_completed and expected.exists():
            return {
                "task": task.run_name,
                "dataset": task.dataset,
                "threshold": task.threshold,
                "status": "skipped",
                "returncode": 0,
            }
        device = devices.get()
        try:
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = device
            log_path = logs_dir / f"{task.run_name}.log"
            with log_path.open("w", encoding="utf-8") as log_handle:
                process = subprocess.run(
                    task_command(args, task),
                    cwd=ROOT,
                    env=environment,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            return {
                "task": task.run_name,
                "dataset": task.dataset,
                "threshold": task.threshold,
                "device": device,
                "status": "ok" if process.returncode == 0 else "failed",
                "returncode": int(process.returncode),
                "log": str(log_path),
            }
        finally:
            devices.put(device)

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(execute, task): task for task in tasks}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                f"{result['task']}: {result['status']} rc={result['returncode']}",
                flush=True,
            )
            (args.out_dir / "task_status.json").write_text(
                json.dumps(results, indent=2), encoding="utf-8"
            )

    failures = [row for row in results if row["returncode"] != 0]
    if failures:
        raise RuntimeError(f"exhaustive PPMI tasks failed: {failures}")
    if not args.no_analysis:
        analyze(args)


if __name__ == "__main__":
    main()
