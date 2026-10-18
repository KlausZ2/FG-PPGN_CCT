#!/usr/bin/env python3
"""Run the all-color-pair dot-product kernel ablation on the current small three."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("MUTAG", "PTC_MR", "COX2")
MODES = ("graph_sum", "pair_shifted_linear", "pair_shifted_quadratic", "pair_squared")
MODE_LABELS = {
    "graph_sum": "Current graph-sum kernel",
    "pair_shifted_linear": "All color pairs: shifted linear",
    "pair_shifted_quadratic": "All color pairs: shifted quadratic",
    "pair_squared": "All color pairs: squared dot",
}


def slug(value: str) -> str:
    return value.lower().replace("-", "_")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_result(path: Path) -> dict:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if len(rows) != 1:
        raise RuntimeError(f"expected one result row in {path}, found {len(rows)}")
    return rows[0]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(out: Path, manifest: dict) -> list[dict]:
    rows: list[dict] = []
    for dataset in manifest["datasets"]:
        for mode in manifest["modes"]:
            result_path = out / mode / slug(dataset) / slug(dataset) / "context_aware_gnn_rows.json"
            if not result_path.exists():
                continue
            record = read_result(result_path)
            rows.append(
                {
                    "dataset": dataset,
                    "color_pair_kernel": mode,
                    "method": MODE_LABELS[mode],
                    "backbone": record["model"],
                    "fusion": record["fusion"],
                    "wl2_pair_mode": record["wl2_pair_mode"],
                    "test_accuracy_mean": float(record["test_acc_mean"]),
                    "test_accuracy_fold_std": float(record["test_acc_std"]),
                    "validation_accuracy_mean": float(record["val_acc_mean"]),
                    "validation_accuracy_fold_std": float(record["val_acc_std"]),
                    "train_seconds": float(record["train_seconds"]),
                    "result_file": str(result_path.resolve()),
                }
            )
    write_csv(out / "ablation_results.csv", rows)
    if not rows:
        return rows

    indexed = {(row["dataset"], row["color_pair_kernel"]): row for row in rows}
    completed = [
        dataset
        for dataset in manifest["datasets"]
        if all((dataset, mode) in indexed for mode in manifest["modes"])
    ]
    macro_test = {
        mode: float(np.mean([indexed[(dataset, mode)]["test_accuracy_mean"] for dataset in completed]))
        for mode in manifest["modes"]
    }
    macro_val = {
        mode: float(np.mean([indexed[(dataset, mode)]["validation_accuracy_mean"] for dataset in completed]))
        for mode in manifest["modes"]
    }
    selected_mode = max(manifest["modes"], key=lambda mode: macro_val[mode])
    baseline_mode = "graph_sum"

    lines = [
        "# Pairwise Color-Dot WL Similarity Ablation",
        "",
        (
            f"Completed {len(completed)}/{len(manifest['datasets'])} datasets with seed "
            f"{manifest['seed']}, 50 epochs, and five-fold nested cross-validation. "
            "All conditions keep the current dataset-specific CA-GNN profile and change only "
            "the graph-level aggregation of context-aware color-token dot products."
        ),
        "",
        "## Results",
        "",
        "| Dataset | Current graph sum | Shifted linear | Shifted quadratic | Squared dot | Best test delta |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for dataset in completed:
        base = indexed[(dataset, baseline_mode)]["test_accuracy_mean"]
        values = []
        best_delta = -float("inf")
        for mode in manifest["modes"]:
            row = indexed[(dataset, mode)]
            values.append(
                f"{100.0 * row['test_accuracy_mean']:.2f} ± "
                f"{100.0 * row['test_accuracy_fold_std']:.2f}%"
            )
            if mode != baseline_mode:
                best_delta = max(best_delta, row["test_accuracy_mean"] - base)
        lines.append(f"| {dataset} | " + " | ".join(values) + f" | {100.0 * best_delta:+.2f} pp |")
    lines.append(
        "| **Macro average** | "
        + " | ".join(f"**{100.0 * macro_test[mode]:.2f}%**" for mode in manifest["modes"])
        + f" | **{100.0 * (max(macro_test[m] for m in manifest['modes'][1:]) - macro_test[baseline_mode]):+.2f} pp** |"
    )
    lines.extend(
        [
            "",
            "## Validation-based selection",
            "",
            "| Kernel | Macro validation | Macro test | Test delta vs current |",
            "|---|---:|---:|---:|",
        ]
    )
    for mode in manifest["modes"]:
        lines.append(
            f"| {MODE_LABELS[mode]} | {100.0 * macro_val[mode]:.2f}% | "
            f"{100.0 * macro_test[mode]:.2f}% | "
            f"{100.0 * (macro_test[mode] - macro_test[baseline_mode]):+.2f} pp |"
        )
    lines.extend(
        [
            "",
            f"The mode selected by macro validation accuracy is `{selected_mode}`. Its macro test "
            f"delta versus the current graph-sum kernel is "
            f"{100.0 * (macro_test[selected_mode] - macro_test[baseline_mode]):+.2f} percentage points.",
            "",
            "## Kernel definitions",
            "",
            "For graph-specific unit color tokens `z_G(c)` and count-derived weights `w_G(c)`, "
            "the new kernels compute `sum_cd w_G(c) w_H(d) f(dot(z_G(c), z_H(d)))` and divide by "
            "the square root of the two self-kernels.",
            "",
            "- `pair_shifted_linear`: `f(s)=(1+s)/2`.",
            "- `pair_shifted_quadratic`: `f(s)=((1+s)/2)^2`.",
            "- `pair_squared`: `f(s)=s^2`.",
            "- The current graph-sum kernel is algebraically the all-pairs linear dot sum followed "
            "  by graph-vector normalization and its existing `[−1,1] -> [0,1]` scale.",
            "",
            "The pairwise kernels are evaluated exactly through finite-dimensional first/second-moment "
            "feature maps; no color pairs are sampled. This is a single-seed exploratory ablation, and "
            "the same three datasets are used for comparison, so small differences should not be read as "
            "a final generalization claim.",
            "",
            "Machine-readable results are in `ablation_results.csv`; commands and source hashes are in `manifest.json`.",
        ]
    )
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--cuda-devices", nargs="+", default=["4", "5", "6", "7"])
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT / "results/pairwise_color_dot_ablation_20261001",
    )
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    args.datasets = [value.upper() for value in args.datasets]
    out = args.run_dir.resolve()
    manifest_path = out / "manifest.json"
    if args.summarize_only:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = summarize(out, manifest)
        print(f"Summarized {len(rows)} rows to {out / 'REPORT.md'}", flush=True)
        return
    if manifest_path.exists():
        raise RuntimeError("run directory already initialized; use a new directory or --summarize-only")

    source_names = [
        "scripts/run_pairwise_color_dot_ablation.py",
        "context_aware_wl/run_context_aware_gnn_search.py",
        "context_aware_wl/run_context_aware_small3.py",
        "scripts/train_gin_gine_wl_node_labels.py",
        "configs/ca_gnn_current.csv",
        "context_aware_wl/semantic_lcb_sparse_consistent_per_dataset_v1.json",
    ]
    snapshot = out / "snapshot"
    hashes = {}
    for name in source_names:
        source = ROOT / name
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[name] = sha256(target)

    config = snapshot / "configs/ca_gnn_current.csv"
    negative_config = snapshot / "context_aware_wl/semantic_lcb_sparse_consistent_per_dataset_v1.json"
    manifest = {
        "datasets": args.datasets,
        "modes": args.modes,
        "seed": args.seed,
        "source_sha256": hashes,
        "commands": {},
        "timings": {},
        "failures": [],
    }
    (out / "logs").mkdir(parents=True)
    tasks = []
    task_index = 0
    for mode in args.modes:
        for dataset in args.datasets:
            command = [
                sys.executable,
                str(ROOT / "context_aware_wl/run_context_aware_gnn_search.py"),
                "--datasets",
                dataset,
                "--models",
                "auto",
                "--use-best-gnn-configs",
                "--best-gnn-config-csv",
                str(config),
                "--negative-schemes",
                "contextual_infonce_lcb_sparse_consistent",
                "--per-dataset-negative-config",
                str(negative_config),
                "--epochs",
                "50",
                "--cv-folds",
                "5",
                "--cv-protocol",
                "nested",
                "--seed",
                str(args.seed),
                "--wl2-mode",
                "exact",
                "--wl2-pair-mode",
                "auto",
                "--color-pair-kernel",
                mode,
                "--runs-dir",
                str(out / mode),
                "--run-name",
                slug(dataset),
            ]
            gpu = args.cuda_devices[task_index % len(args.cuda_devices)]
            task_index += 1
            key = f"{dataset}/{mode}"
            environment = {
                "CUDA_VISIBLE_DEVICES": gpu,
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "PYTHONUNBUFFERED": "1",
            }
            manifest["commands"][key] = {"argv": command, **environment}
            tasks.append((key, gpu, command, environment))
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    gpu_locks = {gpu: threading.Lock() for gpu in args.cuda_devices}

    def run(task) -> tuple[str, int, float]:
        key, gpu, command, environment = task
        # A task's GPU is recorded up front for reproducibility.  The lock is
        # needed because executor completion order need not match round-robin
        # assignment order.
        with gpu_locks[gpu]:
            env = os.environ.copy()
            env.update(environment)
            started = time.monotonic()
            print(f"START {key} gpu={gpu}", flush=True)
            log_path = out / "logs" / f"{slug(key.replace('/', '__'))}.log"
            with log_path.open("w", encoding="utf-8") as log:
                process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            return key, process.returncode, time.monotonic() - started

    with ThreadPoolExecutor(max_workers=len(args.cuda_devices)) as pool:
        futures = [pool.submit(run, task) for task in tasks]
        for future in as_completed(futures):
            key, returncode, elapsed = future.result()
            manifest["timings"][key] = elapsed
            if returncode:
                manifest["failures"].append({"task": key, "returncode": returncode})
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(f"DONE {key} rc={returncode} seconds={elapsed:.1f}", flush=True)

    rows = summarize(out, manifest)
    if manifest["failures"]:
        raise RuntimeError(f"{len(manifest['failures'])} workers failed; see {out / 'logs'}")
    print(f"Saved {len(rows)} rows and report to {out}", flush=True)


if __name__ == "__main__":
    main()
