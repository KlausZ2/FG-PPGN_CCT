#!/usr/bin/env python3
"""Run requested official external graph benchmarks where the cloned repos are usable."""
from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


DEFAULT_DATASETS = ["MUTAG", "PTC_MR", "ENZYMES", "IMDB-BINARY", "BZR", "COX2", "DHFR"]
DEFAULT_MODELS = ["graphcl", "html", "simgrace", "ngnn", "esan"]
FLOAT_PAIR_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s*$")
SSL_RESULT_RE = re.compile(
    r"^EVAL_RESULT\s+val=([0-9]*\.?[0-9]+)\s+"
    r"test=([0-9]*\.?[0-9]+)\s+test_std=([0-9]*\.?[0-9]+)\s*$"
)
NGNN_RE = re.compile(r"Best result -\s*([0-9]*\.?[0-9]+)\s*(?:±|\+/-)\s*([0-9]*\.?[0-9]+)")


@dataclass
class ExternalRecord:
    dataset: str
    model: str
    implementation: str
    protocol: str
    epochs: int
    val_acc: float | None
    test_acc_mean: float | None
    test_acc_std: float | None
    returncode: int
    status: str
    log: str
    seconds: float
    command: str
    notes: str


def safe_name(name: str) -> str:
    return name.lower().replace("-", "_")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def run_cmd(cmd: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT, check=False)
    return int(proc.returncode)


def parse_ssl_log(log_path: Path) -> tuple[float | None, float | None, float | None]:
    val = None
    test = None
    std = None
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        result_match = SSL_RESULT_RE.match(line)
        if result_match:
            val = float(result_match.group(1))
            test = float(result_match.group(2))
            std = float(result_match.group(3))
            continue
        match = FLOAT_PAIR_RE.match(line)
        if match:
            val = float(match.group(1))
            test = float(match.group(2))
    return val, test, std


def parse_ngnn_log(log_path: Path) -> tuple[float | None, float | None]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    matches = list(NGNN_RE.finditer(text))
    if not matches:
        return None, None
    last = matches[-1]
    return float(last.group(1)), float(last.group(2))


def parse_esan_file(path: Path) -> tuple[float | None, float | None, float | None]:
    if not path.exists():
        return None, None, None
    result = torch.load(path, map_location="cpu", weights_only=False)
    val = result.get("Val")
    test = result.get("Test")
    std = result.get("Test std")
    def as_float(value):
        if value is None:
            return None
        return float(value.item() if hasattr(value, "item") else value)
    val = as_float(val)
    test = as_float(test)
    std = as_float(std)

    # For TU datasets ESAN deliberately evaluates each held-out fold through
    # the "Val" curve and writes 300 as a sentinel in the "Test" curve.
    # Report the held-out 10-fold metric rather than that sentinel.
    if test is None or not 0.0 <= test <= 1.0:
        test = val
        std = as_float(result.get("Val std"))
    return val, test, std


def make_task_command(model: str, dataset: str, args: argparse.Namespace, out_dir: Path) -> tuple[list[str], Path, str, int, Path | None]:
    root = repo_root()
    python_path = args.python if args.python.is_absolute() else root / args.python
    python = str(python_path)
    model = model.lower()
    result_file = None

    if model == "graphcl":
        cwd = root / "external/benchmarks/GraphCL/unsupervised_TU"
        (cwd / "logs").mkdir(exist_ok=True)
        cmd = [python, "gsimclr.py", "--DS", dataset, "--lr", str(args.ssl_lr), "--aug", args.ssl_aug, "--seed", str(args.seed)]
        protocol = "official GraphCL unsupervised TU script; embeddings evaluated by repo SVM/LogReg code"
        epochs = 20
    elif model == "html":
        cwd = root / "external/benchmarks/HTML/unsupervised_TU"
        (cwd / "logs").mkdir(exist_ok=True)
        cmd = [
            python,
            "HTML.py",
            "--DS",
            dataset,
            "--lr",
            str(args.ssl_lr),
            "--aug",
            args.ssl_aug,
            "--seed",
            str(args.seed),
            "--iso_logic",
            "--a",
            str(args.html_iso_weight),
            "--subiso_logic",
            "--b",
            str(args.html_subiso_weight),
        ]
        protocol = "official HTML unsupervised TU script; GraphCL backbone plus WL/subiso expertise losses"
        epochs = 20
    elif model == "simgrace":
        cwd = root / "external/benchmarks/simgrace/unsupervised_TU"
        (cwd / "logs").mkdir(exist_ok=True)
        cmd = [
            python,
            "simgrace.py",
            "--DS",
            dataset,
            "--device",
            "cuda:0",
            "--epochs",
            str(args.ssl_epochs),
            "--batch_size",
            str(args.batch_size),
            "--seed",
            str(args.seed),
            "--lr",
            str(args.ssl_lr),
        ]
        protocol = "official SimGRACE unsupervised TU script; embeddings evaluated by repo SVM/LogReg code"
        epochs = args.ssl_epochs
    elif model == "ngnn":
        cwd = root / "external/benchmarks/nestedgnn"
        cmd = [
            python,
            "run_tu.py",
            "--model",
            "NestedGIN",
            "--h",
            str(args.ngnn_h),
            "--layers",
            str(args.ngnn_layers),
            "--hiddens",
            str(args.ngnn_hidden),
            "--node_label",
            "spd",
            "--use_rd",
            "--data",
            dataset,
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--save_appendix",
            f"_{args.run_name}_{safe_name(dataset)}",
            "--keep_old",
        ]
        protocol = "official NGNN TU script; 10-fold CV from repo"
        epochs = args.epochs
    elif model == "esan":
        cwd = root / "external/benchmarks/ESAN"
        files_dir = out_dir / "files"
        files_dir.mkdir(parents=True, exist_ok=True)
        result_file = files_dir / f"esan_{safe_name(dataset)}.pt"
        cmd = [
            python,
            "main.py",
            "--device",
            "0",
            "--gnn_type",
            args.esan_gnn_type,
            "--model",
            args.esan_model,
            "--policy",
            args.esan_policy,
            "--num_hops",
            str(args.esan_num_hops),
            "--num_layer",
            str(args.esan_layers),
            "--emb_dim",
            str(args.esan_emb_dim),
            "--batch_size",
            str(args.batch_size),
            "--learning_rate",
            str(args.esan_lr),
            "--decay_rate",
            "0.5",
            "--decay_step",
            "50",
            "--epochs",
            str(args.epochs),
            "--dataset",
            dataset,
            "--jk",
            "concat",
            "--drop_ratio",
            str(args.esan_dropout),
            "--channels",
            args.esan_channels,
            "--fraction",
            str(args.esan_fraction),
            "--filename",
            str(result_file.resolve()),
        ]
        sampling_note = "" if args.esan_fraction == 1.0 else f"; subgraph fraction={args.esan_fraction:g}"
        hop_note = (
            f"({args.esan_num_hops}-hop)"
            if args.esan_policy in {"ego_nets", "ego_nets_plus"}
            else ""
        )
        protocol = (
            f"official ESAN DSS {args.esan_policy.replace('_', '-')}{hop_note} TU script; "
            f"10-fold CV from repo{sampling_note}"
        )
        epochs = args.epochs
    else:
        raise ValueError(f"unsupported official model: {model}")

    return cmd, cwd, protocol, epochs, result_file


def write_outputs(records: list[ExternalRecord], failures: list[dict], out_dir: Path, args: argparse.Namespace) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [asdict(row) for row in records]
    (out_dir / "summary.partial.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with (out_dir / "summary.partial.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    if failures:
        (out_dir / "failures.partial.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")

    lines = [
        "# Requested Official External Benchmarks",
        "",
        f"- Datasets: {', '.join(args.datasets)}",
        f"- Models: {', '.join(args.models)}",
        f"- Run name: `{args.run_name}`",
        "",
        "| Dataset | Model | Protocol | Test acc | Val acc | Status |",
        "|---|---|---|---:|---:|---|",
    ]
    for rec in sorted(records, key=lambda item: (item.dataset, item.model)):
        test = "NA" if rec.test_acc_mean is None else f"{rec.test_acc_mean:.4f}"
        if rec.test_acc_std is not None:
            test = f"{test} +/- {rec.test_acc_std:.4f}"
        val = "NA" if rec.val_acc is None else f"{rec.val_acc:.4f}"
        lines.append(f"| {rec.dataset} | {rec.model} | {rec.protocol} | {test} | {val} | {rec.status} |")
    if failures:
        lines.extend(["", "## Failures", ""])
        for failure in failures:
            lines.append(f"- {failure['dataset']}/{failure['model']}: rc={failure['returncode']}, log `{failure['log']}`")
    (out_dir / "REQUESTED_OFFICIAL_BENCHMARKS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_one(model: str, dataset: str, cuda_id: str, args: argparse.Namespace, out_dir: Path) -> ExternalRecord:
    log_path = out_dir / "logs" / f"{model}_{safe_name(dataset)}.log"
    cmd, cwd, protocol, epochs, result_file = make_task_command(model, dataset, args, out_dir)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(args.omp_threads)
    env["MKL_NUM_THREADS"] = str(args.omp_threads)
    env["WANDB_MODE"] = "offline"
    env["WANDB_SILENT"] = "true"
    if cuda_id:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_id)

    start = time.time()
    code = run_cmd(cmd, cwd, env, log_path)
    seconds = time.time() - start
    val = None
    test = None
    std = None
    if model in {"graphcl", "html", "simgrace"}:
        val, test, std = parse_ssl_log(log_path)
    elif model == "ngnn":
        test, std = parse_ngnn_log(log_path)
    elif model == "esan" and result_file is not None:
        val, test, std = parse_esan_file(result_file)

    status = "ok" if code == 0 and test is not None else "failed"
    notes = ""
    if code == 0 and test is None:
        notes = "command exited successfully but parser did not find a metric"
    elif code != 0:
        notes = "non-zero exit; inspect log"

    return ExternalRecord(
        dataset=dataset,
        model=model,
        implementation=f"external/benchmarks/{model}",
        protocol=protocol,
        epochs=epochs,
        val_acc=val,
        test_acc_mean=test,
        test_acc_std=std,
        returncode=code,
        status=status,
        log=str(log_path),
        seconds=seconds,
        command=" ".join(cmd),
        notes=notes,
    )


def run_group(tasks: list[tuple[str, str]], jobs: int, devices: list[str], args: argparse.Namespace, out_dir: Path) -> tuple[list[ExternalRecord], list[dict]]:
    records: list[ExternalRecord] = []
    failures: list[dict] = []
    slots: queue.Queue[str] = queue.Queue()
    for idx in range(max(1, jobs)):
        slots.put(devices[idx % len(devices)] if devices else "")

    def worker(model: str, dataset: str) -> ExternalRecord:
        cuda_id = slots.get()
        try:
            return run_one(model, dataset, cuda_id, args, out_dir)
        finally:
            slots.put(cuda_id)

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = [pool.submit(worker, model, dataset) for model, dataset in tasks]
        for future in as_completed(futures):
            rec = future.result()
            print(
                f"{rec.dataset}/{rec.model}: {rec.status}; "
                f"test={rec.test_acc_mean}; seconds={rec.seconds:.1f}; log={rec.log}",
                flush=True,
            )
            records.append(rec)
            if rec.status != "ok":
                failures.append(
                    {
                        "dataset": rec.dataset,
                        "model": rec.model,
                        "returncode": rec.returncode,
                        "log": rec.log,
                        "notes": rec.notes,
                    }
                )
            write_outputs(records, failures, out_dir, args)
    return records, failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=Path(".venv/bin/python"))
    parser.add_argument("--datasets", nargs="*", default=DEFAULT_DATASETS)
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    parser.add_argument("--results-dir", type=Path, default=Path("results/benchmarks"))
    parser.add_argument("--run-name", default="")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--esan-jobs", type=int, default=1)
    parser.add_argument("--cuda-devices", nargs="*", default=["1", "0"])
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--ssl-epochs", type=int, default=50)
    parser.add_argument("--ssl-lr", type=float, default=0.01)
    parser.add_argument("--ssl-aug", default="random2")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--omp-threads", type=int, default=4)
    parser.add_argument("--html-iso-weight", type=int, default=1)
    parser.add_argument("--html-subiso-weight", type=int, default=1)
    parser.add_argument("--ngnn-h", type=int, default=2)
    parser.add_argument("--ngnn-layers", type=int, default=4)
    parser.add_argument("--ngnn-hidden", type=int, default=32)
    parser.add_argument("--esan-policy", default="edge_deleted")
    parser.add_argument("--esan-num-hops", type=int, default=2)
    parser.add_argument("--esan-model", default="dss")
    parser.add_argument("--esan-gnn-type", default="originalgin")
    parser.add_argument("--esan-layers", type=int, default=4)
    parser.add_argument("--esan-emb-dim", type=int, default=32)
    parser.add_argument("--esan-channels", default="64-64")
    parser.add_argument("--esan-lr", type=float, default=0.001)
    parser.add_argument("--esan-dropout", type=float, default=0.0)
    parser.add_argument("--esan-fraction", type=float, default=1.0)
    args = parser.parse_args()
    if not args.run_name:
        args.run_name = "requested_official_models_" + time.strftime("%Y%m%d_%H%M%S")
    args.models = [model.lower() for model in args.models]
    unknown = sorted(set(args.models) - set(DEFAULT_MODELS))
    if unknown:
        raise ValueError(f"unknown official models: {unknown}; available={DEFAULT_MODELS}")
    if not 0.0 < args.esan_fraction <= 1.0:
        raise ValueError("--esan-fraction must be in (0, 1]")
    if args.esan_num_hops < 1:
        raise ValueError("--esan-num-hops must be positive")
    return args


def main() -> None:
    args = parse_args()
    out_dir = args.results_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "command.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")

    light_models = [model for model in args.models if model != "esan"]
    light_tasks = [(model, dataset) for model in light_models for dataset in args.datasets]
    records, failures = run_group(light_tasks, args.jobs, args.cuda_devices, args, out_dir) if light_tasks else ([], [])

    if "esan" in args.models:
        esan_tasks = [("esan", dataset) for dataset in args.datasets]
        esan_records, esan_failures = run_group(esan_tasks, args.esan_jobs, args.cuda_devices, args, out_dir)
        records.extend(esan_records)
        failures.extend(esan_failures)

    write_outputs(records, failures, out_dir, args)
    (out_dir / "summary.json").write_text(json.dumps([asdict(row) for row in records], indent=2), encoding="utf-8")
    if failures:
        (out_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    print(f"wrote {len(records)} record(s) to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
