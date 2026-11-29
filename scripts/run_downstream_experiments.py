#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from molecule_gnn.config import load_config, project_path
from molecule_gnn.downstream_training import (
    INITIALIZATIONS,
    MODELS,
    downstream_run_dir,
)


Job = Tuple[str, str, str, int]


def gpu_snapshot() -> List[Dict[str, Any]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.check_output(command, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return []
    keys = (
        "index",
        "name",
        "memory_total_mib",
        "memory_used_mib",
        "memory_free_mib",
        "utilization_pct",
        "temperature_c",
    )
    rows: List[Dict[str, Any]] = []
    for line in output.strip().splitlines():
        values = [value.strip() for value in line.split(",")]
        row: Dict[str, Any] = dict(zip(keys, values))
        for key in keys:
            if key != "name":
                row[key] = int(row[key])
        rows.append(row)
    return rows


def choose_devices(
    requested: str,
    wait_for_idle_minutes: float,
    max_auto_devices: int,
    utilization_limit: int,
    minimum_free_mib: int,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    if requested.lower() == "cpu":
        return ["cpu"], []
    if requested.lower().startswith("cpu:"):
        count = int(requested.split(":", 1)[1])
        if count < 1:
            raise ValueError("CPU parallelism must be positive")
        return ["cpu"] * count, []
    if requested.lower() != "auto":
        devices = [item.strip() for item in requested.split(",") if item.strip()]
        if not devices:
            raise ValueError("No CUDA devices supplied")
        return devices, gpu_snapshot()

    deadline = time.time() + max(0.0, wait_for_idle_minutes) * 60.0
    while True:
        snapshot = gpu_snapshot()
        candidates = [
            row
            for row in snapshot
            if row["utilization_pct"] <= utilization_limit
            and row["memory_free_mib"] >= minimum_free_mib
        ]
        candidates.sort(
            key=lambda row: (-row["memory_free_mib"], row["utilization_pct"], row["index"])
        )
        if candidates:
            selected = [str(row["index"]) for row in candidates[:max_auto_devices]]
            return selected, snapshot
        if time.time() >= deadline:
            raise RuntimeError(
                "No idle GPU satisfies the auto-selection thresholds. "
                "Use --devices with explicit IDs, --devices cpu, or increase "
                "--wait-for-idle-minutes. Last snapshot: " + json.dumps(snapshot)
            )
        print(
            "[wait-for-idle-gpu] "
            + json.dumps(
                {
                    "utilization_limit_pct": utilization_limit,
                    "minimum_free_mib": minimum_free_mib,
                    "snapshot": snapshot,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        time.sleep(30)


def stream_command(
    command: Sequence[str],
    environment: Dict[str, str],
    log_path: Path,
    prefix: str,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{prefix}] launch: {' '.join(command)}", flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n[launch] " + " ".join(command) + "\n")
        process = subprocess.Popen(
            list(command),
            cwd=ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(f"[{prefix}] {line}", end="", flush=True)
            log.write(line)
            log.flush()
        return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)


def ensure_pretrained_weights(
    cfg: Dict[str, Any], models: Sequence[str], devices: Sequence[str], environment: Dict[str, str]
) -> None:
    missing = [
        model_name
        for model_name in models
        if not project_path(cfg, cfg["pretrained_checkpoints"][model_name]).exists()
    ]
    status = {
        model_name: {
            "path": str(project_path(cfg, cfg["pretrained_checkpoints"][model_name])),
            "exists": model_name not in missing,
        }
        for model_name in models
    }
    print("[pretrained-weight-check] " + json.dumps(status, ensure_ascii=False), flush=True)
    if not missing:
        return
    if all(device == "cpu" for device in devices):
        pretrain_devices = "cpu"
    else:
        pretrain_devices = ",".join(devices)
    stream_command(
        [
            sys.executable,
            "scripts/run_all_experiments.py",
            "--config",
            cfg["pretraining_config"],
            "--devices",
            pretrain_devices,
            "--models",
            ",".join(missing),
        ],
        environment,
        project_path(cfg, cfg["training"]["output_dir"]) / "pretraining_fallback.log",
        "pretraining-fallback",
    )
    still_missing = [
        model_name
        for model_name in missing
        if not project_path(cfg, cfg["pretrained_checkpoints"][model_name]).exists()
    ]
    if still_missing:
        raise RuntimeError(f"Pretraining completed without checkpoints: {still_missing}")


def run_jobs(
    cfg: Dict[str, Any],
    config_path: str,
    jobs: Sequence[Job],
    devices: Sequence[str],
    base_environment: Dict[str, str],
) -> None:
    pending: queue.Queue[Job] = queue.Queue()
    for job in jobs:
        pending.put(job)
    failures: List[Tuple[Job, str]] = []
    failure_lock = threading.Lock()
    stop = threading.Event()

    def worker(device: str) -> None:
        while not stop.is_set():
            try:
                dataset_name, model_name, initialization, seed = pending.get_nowait()
            except queue.Empty:
                return
            job = (dataset_name, model_name, initialization, seed)
            job_id = f"{dataset_name}-{model_name}-{initialization}-seed{seed}"
            run_dir = downstream_run_dir(
                cfg, dataset_name, model_name, initialization, seed
            )
            environment = base_environment.copy()
            environment["CUDA_VISIBLE_DEVICES"] = "" if device == "cpu" else device
            environment["DOWNSTREAM_PHYSICAL_DEVICE"] = device
            command = [
                sys.executable,
                "scripts/train_downstream.py",
                "--config",
                config_path,
                "--dataset",
                dataset_name,
                "--model",
                model_name,
                "--initialization",
                initialization,
                "--seed",
                str(seed),
            ]
            try:
                stream_command(command, environment, run_dir / "train.log", job_id)
            except Exception as exc:  # surface the first subprocess failure cleanly
                with failure_lock:
                    failures.append((job, repr(exc)))
                stop.set()
            finally:
                pending.task_done()

    threads = [
        threading.Thread(target=worker, args=(device,), name=f"gpu-worker-{device}")
        for device in devices
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failures:
        raise RuntimeError(f"Downstream job failures: {failures}")


def _parse_list(raw: str, allowed: Sequence[str], label: str) -> List[str]:
    values = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = sorted(set(values) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown {label}: {unknown}")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the configured pretrained-vs-scratch MoleculeNet matrix"
    )
    parser.add_argument("--config", default="configs/downstream.json")
    parser.add_argument(
        "--devices", default="auto", help="CUDA IDs, auto, cpu, or cpu:N"
    )
    parser.add_argument("--max-auto-devices", type=int, default=4)
    parser.add_argument("--auto-utilization-limit", type=int, default=15)
    parser.add_argument("--auto-minimum-free-mib", type=int, default=12000)
    parser.add_argument("--wait-for-idle-minutes", type=float, default=0.0)
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--initializations", default=",".join(INITIALIZATIONS))
    parser.add_argument("--seeds", default="")
    parser.add_argument("--rerun-complete", action="store_true")
    parser.add_argument("--skip-preprocess", action="store_true")
    parser.add_argument("--skip-report", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    datasets = (
        list(cfg["datasets"])
        if args.datasets.strip().lower() == "all"
        else _parse_list(args.datasets, tuple(cfg["datasets"]), "datasets")
    )
    models = _parse_list(args.models, MODELS, "models")
    initializations = _parse_list(
        args.initializations, INITIALIZATIONS, "initializations"
    )
    seeds = (
        [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
        if args.seeds
        else [int(seed) for seed in cfg["training"]["seeds"]]
    )
    devices, snapshot = choose_devices(
        args.devices,
        args.wait_for_idle_minutes,
        args.max_auto_devices,
        args.auto_utilization_limit,
        args.auto_minimum_free_mib,
    )
    output_root = project_path(cfg, cfg["training"]["output_dir"])
    output_root.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-molecule-gnn")
    environment.setdefault("PYTHONUNBUFFERED", "1")
    environment.setdefault("OMP_NUM_THREADS", "1")
    environment.setdefault("MKL_NUM_THREADS", "1")
    environment.setdefault("OPENBLAS_NUM_THREADS", "1")

    all_jobs = [
        (dataset_name, model_name, initialization, seed)
        for dataset_name in datasets
        for initialization in initializations
        for model_name in models
        for seed in seeds
    ]
    jobs = []
    for job in all_jobs:
        metrics_path = downstream_run_dir(cfg, *job) / "metrics.json"
        if metrics_path.exists() and not args.rerun_complete:
            print(f"[skip-complete] {job}: {metrics_path}", flush=True)
        else:
            jobs.append(job)
    print("[gpu-snapshot] " + json.dumps(snapshot, ensure_ascii=False), flush=True)
    print(
        "[parallel-plan] "
        + json.dumps(
            {
                "physical_devices": devices,
                "parallel_training_processes": len(devices),
                "data_workers_per_process": cfg["training"]["num_workers"],
                "preprocess_workers": cfg["preprocessing"]["workers"],
                "total_selected_runs": len(all_jobs),
                "already_complete": len(all_jobs) - len(jobs),
                "pending_runs": len(jobs),
                "datasets": datasets,
                "models": models,
                "initializations": initializations,
                "seeds": seeds,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    ensure_pretrained_weights(cfg, models, devices, environment)

    if not args.skip_preprocess:
        stream_command(
            [
                sys.executable,
                "scripts/preprocess_downstream.py",
                "--config",
                args.config,
                "--dataset",
                "all"
                if set(datasets) == set(cfg["datasets"])
                else ",".join(datasets),
            ],
            environment,
            output_root / "preprocess.log",
            "downstream-preprocess",
        )
    if jobs:
        run_jobs(cfg, args.config, jobs, devices, environment)

    full_matrix = (
        set(datasets) == set(cfg["datasets"])
        and set(models) == set(MODELS)
        and set(initializations) == set(INITIALIZATIONS)
        and set(seeds) == set(int(seed) for seed in cfg["training"]["seeds"])
    )
    if not args.skip_report:
        report_command = [
            sys.executable,
            "scripts/build_downstream_report.py",
            "--config",
            args.config,
        ]
        if not full_matrix:
            report_command.append("--allow-partial")
        report_environment = environment.copy()
        report_environment["CUDA_VISIBLE_DEVICES"] = ""
        stream_command(
            report_command,
            report_environment,
            output_root / "report.log",
            "downstream-report",
        )
    print("[complete] downstream experiment matrix finished", flush=True)


if __name__ == "__main__":
    main()
