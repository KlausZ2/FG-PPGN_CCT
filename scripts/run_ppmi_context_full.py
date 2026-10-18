#!/usr/bin/env python3
"""Run controlled co-occurrence versus PPMI experiments on the fixed datasets.

Both arms use the fixed GIN + ca_sep profile with learned 1-WL/2-WL scalars. The current
semantic-negative and node-addition generative-negative schemes are enabled by
default, and all settings other than the color-pair objective are held fixed.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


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


@dataclass(frozen=True)
class Task:
    dataset: str
    objective: str
    run_name: str


def slug(name: str) -> str:
    return name.lower().replace("-", "_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-protocol", choices=["nested", "paper"], default="nested")
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--cuda-devices", nargs="+", default=["4", "5"])
    parser.add_argument("--prefix", default="ppmi_full")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "context_aware_wl/runs")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "context_aware_wl/ppmi_full_analysis",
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
    args.datasets = [dataset.upper() for dataset in args.datasets]
    if args.jobs <= 0:
        raise ValueError("--jobs must be positive")
    if args.epochs <= 0 or args.cv_folds < 2:
        raise ValueError("epochs must be positive and cv-folds must be at least 2")
    return args


def task_command(args: argparse.Namespace, task: Task) -> list[str]:
    command = [
        sys.executable,
        str(RUNNER),
        "--datasets",
        task.dataset,
        "--base-objective",
        task.objective,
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


def main() -> None:
    args = parse_args()
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = args.out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "experiment_args.json").write_text(
        json.dumps(vars(args), indent=2, default=str), encoding="utf-8"
    )

    tasks = []
    for dataset in args.datasets:
        tasks.extend(
            [
                Task(dataset, "cooccur", f"{args.prefix}_{slug(dataset)}_cooccur_ref"),
                Task(dataset, "ppmi", f"{args.prefix}_{slug(dataset)}_new"),
            ]
        )

    devices: queue.Queue[str] = queue.Queue()
    for index in range(max(1, args.jobs)):
        devices.put(args.cuda_devices[index % len(args.cuda_devices)])

    def execute(task: Task) -> dict:
        expected = args.runs_dir / task.run_name / "context_aware_gnn_rows.json"
        if args.skip_completed and expected.exists():
            return {"task": task.run_name, "dataset": task.dataset, "objective": task.objective, "status": "skipped", "returncode": 0}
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
                "objective": task.objective,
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
        raise RuntimeError(f"PPMI experiment tasks failed: {failures}")
    if args.no_analysis:
        return

    cooccur_template = str(args.runs_dir / f"{args.prefix}_{{slug}}_cooccur_ref")
    ppmi_template = str(args.runs_dir / f"{args.prefix}_{{slug}}_new")
    analysis_command = [
        sys.executable,
        str(ANALYZER),
        "--datasets",
        *args.datasets,
        "--best-config-csv",
        str(args.best_config_csv),
        "--out-dir",
        str(args.out_dir),
        "--pair-jobs",
        str(args.jobs),
        "--cooccur-run-template",
        cooccur_template,
        "--ppmi-run-template",
        ppmi_template,
    ]
    subprocess.run(analysis_command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
