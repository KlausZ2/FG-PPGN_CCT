#!/usr/bin/env python3
"""Run the official ESAN repository as an external-code benchmark."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch


DEFAULT_ESAN_DATASETS = ["MUTAG", "PTC", "PROTEINS", "NCI1", "IMDB-BINARY", "IMDB-MULTI"]
REQUIRED_MODULES = ["wandb", "ogb", "deepsnap", "yacs"]
PIP_PACKAGES = ["wandb==0.12.1", "ogb==1.3.1", "deepsnap==0.2.1", "yacs==0.1.8"]


def check_missing(python: Path) -> list[str]:
    code = (
        "mods = " + repr(REQUIRED_MODULES) + "\n"
        "missing = []\n"
        "for mod in mods:\n"
        "    try:\n"
        "        __import__(mod)\n"
        "    except Exception:\n"
        "        missing.append(mod)\n"
        "print('\\n'.join(missing))\n"
    )
    proc = subprocess.run([str(python), "-c", code], text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        return REQUIRED_MODULES
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def install_missing(python: Path) -> None:
    cmd = [str(python), "-m", "pip", "install", *PIP_PACKAGES]
    subprocess.run(cmd, check=True)


def run_command(cmd: list[str], *, cwd: Path, env: dict[str, str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=log_fh, stderr=subprocess.STDOUT, check=False)
    return int(proc.returncode)


def load_result(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        result = torch.load(path, map_location="cpu")
    except Exception as exc:
        return {"load_error": str(exc), "path": str(path)}
    out = {"path": str(path)}
    for key, value in result.items():
        if hasattr(value, "item"):
            value = value.item()
        try:
            out[str(key)] = float(value)
        except Exception:
            out[str(key)] = str(value)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=Path(".venv/bin/python"))
    parser.add_argument("--esan-dir", type=Path, default=Path("external/benchmarks/ESAN"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/benchmarks"))
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--datasets", nargs="*", default=DEFAULT_ESAN_DATASETS)
    parser.add_argument("--device", type=str, default="1")
    parser.add_argument("--install-missing", action="store_true")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--emb-dim", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--policy", choices=["edge_deleted", "node_deleted", "ego_nets", "ego_nets_plus"], default="edge_deleted")
    parser.add_argument("--model", choices=["deepsets", "dss", "gnn"], default="dss")
    parser.add_argument("--gnn-type", type=str, default="originalgin")
    parser.add_argument("--channels", type=str, default="64-64")
    parser.add_argument("--num-layer", type=int, default=4)
    parser.add_argument("--jk", type=str, default="concat")
    parser.add_argument("--drop-ratio", type=float, default=0.0)
    parser.add_argument("--test", action="store_true", help="Run only ESAN's one-fold quick test path.")
    args = parser.parse_args()
    if not args.run_name:
        args.run_name = time.strftime("esan_official_%Y%m%d_%H%M%S")
    return args


def main() -> None:
    args = parse_args()
    out_dir = args.results_dir / args.run_name
    logs_dir = out_dir / "logs"
    files_dir = out_dir / "files"
    out_dir.mkdir(parents=True, exist_ok=True)
    files_dir.mkdir(parents=True, exist_ok=True)

    missing = check_missing(args.python)
    if missing and args.install_missing:
        install_missing(args.python)
        missing = check_missing(args.python)
    if missing:
        manifest = {
            "status": "missing_dependencies",
            "missing_modules": missing,
            "pip_packages": PIP_PACKAGES,
            "message": "Run again with --install-missing after the main experiments if installing into .venv is acceptable.",
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        raise RuntimeError(f"missing ESAN dependencies: {missing}")

    env = os.environ.copy()
    env["WANDB_MODE"] = "disabled"
    env["WANDB_SILENT"] = "true"
    if args.device:
        env["CUDA_VISIBLE_DEVICES"] = str(args.device)
        esan_device_arg = "0"
    else:
        esan_device_arg = "0"

    records = []
    failures = []
    for dataset in args.datasets:
        prep_cmd = [str(args.python.resolve()), "data.py", "--dataset", dataset]
        prep_log = logs_dir / f"{dataset.lower().replace('-', '_')}_prepare.log"
        prep_code = run_command(prep_cmd, cwd=args.esan_dir, env=env, log_path=prep_log)
        if prep_code != 0:
            failures.append({"dataset": dataset, "stage": "prepare", "returncode": prep_code, "log": str(prep_log)})
            continue

        result_path = files_dir / f"{dataset.lower().replace('-', '_')}.pt"
        run_cmd = [
            str(args.python.resolve()),
            "main.py",
            "--device",
            esan_device_arg,
            "--gnn_type",
            args.gnn_type,
            "--model",
            args.model,
            "--policy",
            args.policy,
            "--num_layer",
            str(args.num_layer),
            "--emb_dim",
            str(args.emb_dim),
            "--batch_size",
            str(args.batch_size),
            "--learning_rate",
            str(args.learning_rate),
            "--decay_rate",
            "0.5",
            "--decay_step",
            "50",
            "--epochs",
            str(args.epochs),
            "--dataset",
            dataset,
            "--jk",
            args.jk,
            "--drop_ratio",
            str(args.drop_ratio),
            "--channels",
            args.channels,
            "--filename",
            str(result_path.resolve()),
        ]
        if args.test:
            run_cmd.append("--test")
        run_log = logs_dir / f"{dataset.lower().replace('-', '_')}_run.log"
        run_code = run_command(run_cmd, cwd=args.esan_dir, env=env, log_path=run_log)
        if run_code != 0:
            failures.append({"dataset": dataset, "stage": "run", "returncode": run_code, "log": str(run_log)})
            continue
        result = load_result(result_path)
        result.update(
            {
                "dataset": dataset,
                "implementation": "official ESAN repository external/benchmarks/ESAN",
                "epochs": args.epochs,
                "policy": args.policy,
                "model": args.model,
                "gnn_type": args.gnn_type,
                "log": str(run_log),
            }
        )
        records.append(result)
        (out_dir / "summary.partial.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

    manifest = {
        "status": "complete" if records else "failed",
        "records": records,
        "failures": failures,
        "datasets": args.datasets,
        "note": "Official ESAN uses its repository splitting/protocol; do not mix these rows with the local 5-fold same-protocol table.",
    }
    (out_dir / "summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if failures:
        (out_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    if not records:
        raise RuntimeError(f"no successful ESAN runs; failures={failures}")
    print(f"wrote {len(records)} ESAN record(s) to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
