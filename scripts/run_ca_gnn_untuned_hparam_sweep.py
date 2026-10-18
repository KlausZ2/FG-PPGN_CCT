#!/usr/bin/env python3
"""Targeted sweep for CA-GNN hyperparameters left fixed in the original search.

Every task keeps the per-dataset backbone, context configuration, fusion, node
label mask, hidden size, depth, and dropout from gnn_context_aware_best.csv.
Only one previously fixed training/context hyperparameter is changed at a time.
Candidates must be ranked by validation accuracy; test accuracy is retained for
the final, validation-selected comparison only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "context_aware_wl/run_context_aware_gnn_search.py"
DEFAULT_DATASETS = ("MUTAG", "PTC_MR", "ENZYMES", "IMDB-BINARY", "BZR", "COX2", "DHFR")
DGCNN_DATASETS = ("MUTAG", "PTC_MR", "ENZYMES")
LEARNED_DATASETS = ("ENZYMES", "IMDB-BINARY", "COX2")
MASKED_DATASETS = ("MUTAG", "PTC_MR", "BZR", "DHFR")


@dataclass(frozen=True)
class SweepConfig:
    name: str
    cli: tuple[str, ...]
    datasets: tuple[str, ...] = DEFAULT_DATASETS


CONFIGS = (
    SweepConfig("control", ()),
    SweepConfig("lr_3e4", ("--lr", "0.0003")),
    SweepConfig("lr_3e3", ("--lr", "0.003")),
    SweepConfig("weight_decay_1e4", ("--weight-decay", "0.0001")),
    SweepConfig("weight_decay_1e3", ("--weight-decay", "0.001")),
    SweepConfig("contrastive_weight_003", ("--contrastive-weight", "0.03")),
    SweepConfig("contrastive_weight_03", ("--contrastive-weight", "0.3")),
    SweepConfig("contrastive_tau_01", ("--contrastive-tau", "0.1")),
    SweepConfig("contrastive_tau_05", ("--contrastive-tau", "0.5")),
    SweepConfig("wl_tau_01", ("--wl-tau", "0.1")),
    SweepConfig("wl_tau_05", ("--wl-tau", "0.5")),
    SweepConfig("projection_dim_32", ("--projection-dim", "32")),
    SweepConfig("projection_dim_128", ("--projection-dim", "128")),
    SweepConfig("batch_size_64", ("--batch-size", "64")),
    SweepConfig("batch_size_256", ("--batch-size", "256")),
    SweepConfig("lr_decay_step_25", ("--lr-decay-step", "25")),
    SweepConfig("context_dim_64", ("--context-dim", "64")),
    SweepConfig("context_dim_256", ("--context-dim", "256")),
    SweepConfig("context_alpha_05", ("--context-alpha", "0.5")),
    SweepConfig("context_alpha_20", ("--context-alpha", "2.0")),
    SweepConfig("pooling_mean", ("--pooling", "mean")),
    SweepConfig("pooling_add", ("--pooling", "add")),
    SweepConfig("sortpool_k_15", ("--sortpool-k", "15"), DGCNN_DATASETS),
    SweepConfig("sortpool_k_50", ("--sortpool-k", "50"), DGCNN_DATASETS),
    SweepConfig("affinity_hidden_64", ("--affinity-hidden-dim", "64"), LEARNED_DATASETS),
    SweepConfig("affinity_dropout_03", ("--affinity-dropout", "0.3"), LEARNED_DATASETS),
    SweepConfig("affinity_supervision_003", ("--affinity-supervision-weight", "0.03"), LEARNED_DATASETS),
    SweepConfig("affinity_supervision_03", ("--affinity-supervision-weight", "0.3"), LEARNED_DATASETS),
    SweepConfig("mask_scope_wl", ("--node-label-mask-scope", "wl"), MASKED_DATASETS),
    SweepConfig("mask_scope_gin", ("--node-label-mask-scope", "gin"), MASKED_DATASETS),
    SweepConfig(
        "mutag_batch64_mask_wl",
        ("--batch-size", "64", "--node-label-mask-scope", "wl"),
        ("MUTAG",),
    ),
    SweepConfig(
        "enzymes_sort50_affsup03",
        ("--sortpool-k", "50", "--affinity-supervision-weight", "0.3"),
        ("ENZYMES",),
    ),
    SweepConfig(
        "imdb_context256_cw03",
        ("--context-dim", "256", "--contrastive-weight", "0.3"),
        ("IMDB-BINARY",),
    ),
    SweepConfig(
        "bzr_mask_wl_wd1e4",
        ("--node-label-mask-scope", "wl", "--weight-decay", "0.0001"),
        ("BZR",),
    ),
    SweepConfig(
        "cox2_projection32_lr3e3",
        ("--projection-dim", "32", "--lr", "0.003"),
        ("COX2",),
    ),
    SweepConfig(
        "dhfr_projection128_context256",
        ("--projection-dim", "128", "--context-dim", "256"),
        ("DHFR",),
    ),
)


def safe_name(value: str) -> str:
    return value.lower().replace("-", "_")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def result_path(suite_dir: Path, config: SweepConfig, dataset: str) -> Path:
    return suite_dir / "tasks" / config.name / safe_name(dataset) / "context_aware_gnn_rows.json"


def load_task_result(suite_dir: Path, config: SweepConfig, dataset: str) -> dict | None:
    path = result_path(suite_dir, config, dataset)
    if not path.exists():
        return None
    rows = json.loads(path.read_text(encoding="utf-8"))
    if len(rows) != 1:
        raise RuntimeError(f"expected one result row in {path}, found {len(rows)}")
    row = dict(rows[0])
    row["sweep_config"] = config.name
    row["sweep_cli"] = " ".join(config.cli)
    row["result_path"] = str(path)
    return row


def run_task(
    suite_dir: Path,
    config: SweepConfig,
    dataset: str,
    device: str,
    args: argparse.Namespace,
) -> dict:
    existing = load_task_result(suite_dir, config, dataset)
    if existing is not None and not args.rerun:
        existing["task_status"] = "reused"
        return existing

    task_root = suite_dir / "tasks" / config.name
    log_path = suite_dir / "logs" / f"{config.name}_{safe_name(dataset)}.log"
    task_root.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(args.python),
        "-u",
        str(RUNNER),
        "--datasets",
        dataset,
        "--runs-dir",
        str(task_root),
        "--run-name",
        safe_name(dataset),
        "--use-best-gnn-configs",
        "--epochs",
        str(args.epochs),
        "--cv-folds",
        str(args.cv_folds),
        "--cv-protocol",
        "nested",
        "--seed",
        str(args.seed),
        "--jobs",
        "1",
        *config.cli,
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = device
    env["OMP_NUM_THREADS"] = str(args.omp_threads)
    env["MKL_NUM_THREADS"] = str(args.omp_threads)
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log_handle:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{config.name}/{dataset} failed with rc={proc.returncode}; log={log_path}"
        )
    row = load_task_result(suite_dir, config, dataset)
    if row is None:
        raise RuntimeError(f"{config.name}/{dataset} produced no result; log={log_path}")
    row["task_status"] = "ok"
    row["task_seconds"] = time.time() - started
    row["cuda_device"] = device
    row["task_log"] = str(log_path)
    return row


def ranked_rows(rows: list[dict]) -> list[dict]:
    ranked: list[dict] = []
    for dataset in DEFAULT_DATASETS:
        group = [row for row in rows if row["dataset"] == dataset]
        group.sort(
            key=lambda row: (
                -float(row["val_acc_mean"]),
                float(row["val_acc_std"]),
                row["sweep_config"],
            )
        )
        for rank, row in enumerate(group, start=1):
            item = dict(row)
            item["validation_rank"] = rank
            ranked.append(item)
    return ranked


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-name", default="ca_gnn_untuned_hparams_50ep_20260819")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "context_aware_wl/runs")
    parser.add_argument("--python", type=Path, default=ROOT / ".venv/bin/python")
    parser.add_argument("--devices", nargs="+", default=["2", "3", "4", "5", "6", "7"])
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--omp-threads", type=int, default=2)
    parser.add_argument("--configs", nargs="*", default=[])
    parser.add_argument("--datasets", nargs="*", default=[])
    parser.add_argument(
        "--pairs",
        nargs="*",
        default=[],
        metavar="CONFIG:DATASET",
        help="Run only explicit config/dataset pairs, overriding --configs and --datasets.",
    )
    parser.add_argument("--rerun", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    suite_dir = args.runs_dir / args.suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)
    config_by_name = {config.name: config for config in CONFIGS}
    selected_configs = [config for config in CONFIGS if not args.configs or config.name in args.configs]
    unknown = sorted(set(args.configs) - {config.name for config in CONFIGS})
    if unknown:
        raise ValueError(f"unknown configs: {unknown}")
    if args.pairs:
        tasks = []
        for pair in args.pairs:
            if ":" not in pair:
                raise ValueError(f"invalid --pairs item {pair!r}; expected CONFIG:DATASET")
            config_name, dataset = pair.split(":", 1)
            dataset = dataset.upper()
            if config_name not in config_by_name:
                raise ValueError(f"unknown config in --pairs: {config_name}")
            config = config_by_name[config_name]
            if dataset not in config.datasets:
                raise ValueError(f"config {config_name} does not apply to {dataset}")
            tasks.append((config, dataset))
    else:
        dataset_filter = {item.upper() for item in args.datasets}
        tasks = [
            (config, dataset)
            for config in selected_configs
            for dataset in config.datasets
            if not dataset_filter or dataset in dataset_filter
        ]
    metadata = {
        "suite_name": args.suite_name,
        "epochs": args.epochs,
        "cv_folds": args.cv_folds,
        "cv_protocol": "nested",
        "seed": args.seed,
        "devices": args.devices,
        "jobs": args.jobs,
        "selection_metric": "val_acc_mean",
        "tasks": [{"config": config.name, "dataset": dataset, "cli": config.cli} for config, dataset in tasks],
    }
    (suite_dir / "sweep_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Submitting {len(tasks)} tasks across {args.jobs} slots on GPUs {args.devices}", flush=True)

    rows: list[dict] = []
    failures: list[dict] = []
    if args.jobs > len(args.devices):
        raise ValueError("--jobs cannot exceed the number of --devices")
    device_slots: queue.Queue[str] = queue.Queue()
    for device in args.devices[: args.jobs]:
        device_slots.put(device)

    def run_with_slot(config: SweepConfig, dataset: str) -> tuple[dict | None, str, str | None]:
        device = device_slots.get()
        try:
            return run_task(suite_dir, config, dataset, device, args), device, None
        except Exception as exc:  # keep the rest of the sweep running
            return None, device, str(exc)
        finally:
            device_slots.put(device)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {}
        for config, dataset in tasks:
            future = pool.submit(run_with_slot, config, dataset)
            futures[future] = (config, dataset)
        for future in as_completed(futures):
            config, dataset = futures[future]
            row, device, error = future.result()
            if row is not None:
                rows.append(row)
                print(
                    f"{config.name}/{dataset}: {row['task_status']} gpu={device} "
                    f"val={float(row['val_acc_mean']):.4f} test={float(row['test_acc_mean']):.4f}",
                    flush=True,
                )
            else:
                failures.append({"config": config.name, "dataset": dataset, "device": device, "error": error})
                print(f"{config.name}/{dataset}: FAILED {error}", flush=True)
            ordered = ranked_rows(rows)
            write_csv(suite_dir / "sweep_rows.partial.csv", ordered)
            (suite_dir / "failures.partial.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")

    ordered = ranked_rows(rows)
    write_csv(suite_dir / "sweep_rows.csv", ordered)
    (suite_dir / "sweep_rows.json").write_text(json.dumps(ordered, indent=2), encoding="utf-8")
    winners = [row for row in ordered if row["validation_rank"] == 1]
    write_csv(suite_dir / "validation_winners.csv", winners)
    (suite_dir / "validation_winners.json").write_text(json.dumps(winners, indent=2), encoding="utf-8")
    if failures:
        (suite_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
        raise RuntimeError(f"{len(failures)} task(s) failed; see {suite_dir / 'failures.json'}")
    print(f"Completed {len(rows)} tasks; results={suite_dir}", flush=True)


if __name__ == "__main__":
    main()
