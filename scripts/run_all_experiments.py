#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from molecule_gnn.config import load_config, project_path


MODELS = ("fg_ppgn", "ppgn", "gin_plus_rwse")


def gpu_snapshot() -> List[Dict[str, str]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.free,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.check_output(command, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    keys = ("index", "name", "memory_total_mib", "memory_free_mib", "utilization_pct", "temperature_c")
    for line in output.strip().splitlines():
        values = [value.strip() for value in line.split(",")]
        rows.append(dict(zip(keys, values)))
    return rows


def stream_command(command: List[str], env: Dict[str, str], log_path: Path) -> None:
    print("[launch] " + " ".join(command), flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n[launch] " + " ".join(command) + "\n")
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all three ZINC-250K experiments")
    parser.add_argument("--config", default="configs/experiment.json")
    parser.add_argument("--devices", default="4,5", help="CUDA ids, or 'cpu'")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--rerun-complete", action="store_true")
    parser.add_argument("--skip-preprocess", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    output_root = project_path(cfg, cfg["training"]["output_dir"])
    output_root.mkdir(parents=True, exist_ok=True)
    launcher_log = output_root / "launcher.log"
    snapshot = gpu_snapshot()
    print("[gpu-snapshot] " + json.dumps(snapshot, ensure_ascii=False), flush=True)

    environment = os.environ.copy()
    environment.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-zinc250k")
    environment.setdefault("PYTHONUNBUFFERED", "1")
    environment.setdefault("OMP_NUM_THREADS", "1")
    environment.setdefault("MKL_NUM_THREADS", "1")
    if args.devices.lower() == "cpu":
        environment["CUDA_VISIBLE_DEVICES"] = ""
        process_count = 1
    else:
        device_ids = [item.strip() for item in args.devices.split(",") if item.strip()]
        if not device_ids:
            raise ValueError("No CUDA devices supplied")
        environment["CUDA_VISIBLE_DEVICES"] = ",".join(device_ids)
        process_count = len(device_ids)
    print(
        "[parallel-plan] "
        + json.dumps(
            {
                "physical_cuda_devices": environment["CUDA_VISIBLE_DEVICES"],
                "ddp_processes": process_count,
                "data_workers_per_process": cfg["training"]["num_workers"],
                "preprocess_workers": cfg["dataset"]["preprocess_workers"],
                "model_schedule": args.models.split(","),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    processed = project_path(cfg, cfg["dataset"]["processed_dir"])
    if not args.skip_preprocess and not (processed / "COMPLETE").exists():
        stream_command(
            [sys.executable, "scripts/preprocess_zinc250k.py", "--config", args.config],
            environment,
            launcher_log,
        )

    for model_name in [item.strip() for item in args.models.split(",") if item.strip()]:
        if model_name not in MODELS:
            raise ValueError(f"Unknown model {model_name}")
        metrics_path = output_root / model_name / "metrics.json"
        if metrics_path.exists() and not args.rerun_complete:
            print(f"[skip] completed {model_name}: {metrics_path}", flush=True)
            continue
        if process_count > 1:
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={process_count}",
                "scripts/train.py",
                "--config",
                args.config,
                "--model",
                model_name,
            ]
        else:
            command = [
                sys.executable,
                "scripts/train.py",
                "--config",
                args.config,
                "--model",
                model_name,
            ]
        stream_command(command, environment, launcher_log)

    stream_command(
        [sys.executable, "scripts/build_report.py", "--config", args.config],
        environment,
        launcher_log,
    )
    print("[complete] all requested experiments and report finished", flush=True)


if __name__ == "__main__":
    main()
