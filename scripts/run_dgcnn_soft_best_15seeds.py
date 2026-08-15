#!/usr/bin/env python3
"""Run the best MUTAG DGCNN+soft-WL setting across 15 seeds."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


BEST_H1 = 2
BEST_H2 = 4
BEST_MASK = (0, 2, 3)


@dataclass(frozen=True)
class Task:
    seed: int
    run_name: str
    run_dir: Path
    cmd: list[str]


def parse_cuda_devices(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def build_command(args: argparse.Namespace, seed: int, run_name: str, run_root: Path) -> list[str]:
    return [
        sys.executable,
        str(args.train_script),
        "--datasets",
        "MUTAG",
        "--data-root",
        str(args.data_root),
        "--results-dir",
        str(run_root),
        "--run-name",
        run_name,
        "--mode",
        "wlcl",
        "--models",
        "dgcnn",
        "--feature-policy",
        args.feature_policy,
        "--pooling",
        args.pooling,
        "--sortpool-k",
        str(args.sortpool_k),
        "--hidden-dim",
        str(args.hidden_dim),
        "--num-layers",
        str(args.num_layers),
        "--dropout",
        str(args.dropout),
        "--lr",
        str(args.lr),
        "--lr-decay-step",
        str(args.lr_decay_step),
        "--lr-decay-gamma",
        str(args.lr_decay_gamma),
        "--weight-decay",
        str(args.weight_decay),
        "--epochs",
        str(args.epochs),
        "--cv-folds",
        str(args.cv_folds),
        "--cv-protocol",
        args.cv_protocol,
        "--batch-size",
        str(args.batch_size),
        "--seed",
        str(seed),
        "--node-label-mask",
        *[str(item) for item in BEST_MASK],
        "--node-label-mask-name",
        "mask_0_2_3",
        "--node-label-mask-scope",
        "both",
        "--wl-orders",
        "1",
        "2",
        "--h1",
        str(BEST_H1),
        "--h2",
        str(BEST_H2),
        "--wl-match-mode",
        "soft",
        "--contrastive-weight",
        str(args.contrastive_weight),
        "--soft-wl-dim",
        str(args.soft_wl_dim),
        "--soft-wl-alpha",
        str(args.soft_wl_alpha),
        "--soft-wl-epochs",
        str(args.soft_wl_epochs),
        "--soft-wl-samples-per-graph",
        str(args.soft_wl_samples_per_graph),
        "--soft-wl-negatives",
        str(args.soft_wl_negatives),
        "--soft-wl-batch-size",
        str(args.soft_wl_batch_size),
        "--soft-wl-lr",
        str(args.soft_wl_lr),
        "--soft-wl-temperature",
        str(args.soft_wl_temperature),
        "--soft-wl-weight-decay",
        str(args.soft_wl_weight_decay),
        "--soft-wl-init-mode",
        args.soft_wl_init_mode,
        "--soft-wl-device",
        "cpu" if args.no_cuda else "cuda",
        "--no-figure4",
    ] + (["--no-cuda"] if args.no_cuda else [])


def load_record(task: Task) -> dict | None:
    path = task.run_dir / "summary.json"
    if not path.exists():
        return None
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        if row.get("dataset") == "MUTAG" and row.get("model") == "dgcnn" and row.get("variant") == "wlcl":
            return row
    return None


def result_row(task: Task, status: str, message: str = "") -> dict:
    record = load_record(task)
    return {
        "seed": task.seed,
        "status": status if record is None else "completed",
        "test_acc_mean": record.get("test_acc_mean", "") if record else "",
        "test_acc_std": record.get("test_acc_std", "") if record else "",
        "val_acc_mean": record.get("val_acc_mean", "") if record else "",
        "val_acc_std": record.get("val_acc_std", "") if record else "",
        "train_seconds": record.get("train_seconds", "") if record else "",
        "run_dir": str(task.run_dir),
        "message": message,
    }


def write_outputs(args: argparse.Namespace, tasks: list[Task], rows: list[dict]) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows_by_seed = {int(row["seed"]): row for row in rows}
    full_rows = [rows_by_seed.get(task.seed, result_row(task, "pending")) for task in tasks]
    with (args.out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(full_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(full_rows)

    completed = [
        row
        for row in full_rows
        if row["status"] == "completed" and str(row["test_acc_mean"]) not in {"", "nan"}
    ]
    ranked = sorted(completed, key=lambda row: (float(row["test_acc_mean"]), -float(row["test_acc_std"])), reverse=True)
    best = ranked[0] if ranked else None
    lines = [
        "# MUTAG DGCNN + Soft-WL Best Setting: 15 Seeds",
        "",
        f"- Setting: h=({BEST_H1},{BEST_H2}), mask={list(BEST_MASK)}, soft matching only",
        f"- Protocol: {args.cv_folds}-fold {args.cv_protocol} CV, {args.epochs} epochs, DGCNN sortpool_k={args.sortpool_k}",
        f"- Seeds: {', '.join(str(task.seed) for task in tasks)}",
    ]
    if best is not None:
        lines.append(
            f"- Current best: seed {best['seed']} with {float(best['test_acc_mean']):.4f} +/- {float(best['test_acc_std']):.4f}"
        )
    lines.extend(
        [
            "",
            "| Rank | Seed | Status | Test Acc | Std | Val Acc | Seconds | Run Dir |",
            "|---:|---:|---|---:|---:|---:|---:|---|",
        ]
    )
    for rank, row in enumerate(ranked + [row for row in full_rows if row["status"] != "completed"], start=1):
        acc = f"{float(row['test_acc_mean']):.4f}" if row["test_acc_mean"] != "" else ""
        std = f"{float(row['test_acc_std']):.4f}" if row["test_acc_std"] != "" else ""
        val = f"{float(row['val_acc_mean']):.4f}" if row["val_acc_mean"] != "" else ""
        secs = f"{float(row['train_seconds']):.1f}" if row["train_seconds"] != "" else ""
        lines.append(f"| {rank} | {row['seed']} | {row['status']} | {acc} | {std} | {val} | {secs} | `{row['run_dir']}` |")
    (args.out_dir / "DGCNN_SOFT_BEST_15SEEDS.md").write_text("\n".join(lines), encoding="utf-8")


def run_task(args: argparse.Namespace, task: Task, cuda_device: str | None) -> dict:
    if (task.run_dir / "summary.json").exists() and not args.force:
        return result_row(task, "reused")
    task.run_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if cuda_device is not None and not args.no_cuda:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
    if args.threads_per_worker > 0:
        env["OMP_NUM_THREADS"] = str(args.threads_per_worker)
        env["MKL_NUM_THREADS"] = str(args.threads_per_worker)
        env["OPENBLAS_NUM_THREADS"] = str(args.threads_per_worker)
    log_path = task.run_dir / "runner_subprocess.log"
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '')}\n")
        log.write(f"OMP_NUM_THREADS={env.get('OMP_NUM_THREADS', '')}\n")
        log.write(" ".join(task.cmd) + "\n\n")
        log.flush()
        subprocess.run(task.cmd, cwd=args.repo_root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return result_row(task, "completed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--train-script", type=Path, default=Path("scripts/train_gin_gine_wl_node_labels.py"))
    parser.add_argument("--data-root", type=Path, default=Path("data/TUDataset"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/gin_gine_wl"))
    parser.add_argument("--run-name", type=str, default="dgcnn_soft_best_15seeds_5fold_50ep")
    parser.add_argument("--base-seed", type=int, default=20260724)
    parser.add_argument("--num-seeds", type=int, default=15)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-protocol", choices=["nested", "paper"], default="nested")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--pooling", choices=["auto", "add", "mean"], default="auto")
    parser.add_argument("--sortpool-k", type=int, default=30)
    parser.add_argument("--feature-policy", choices=["auto", "gin-paper", "degree", "constant", "provided"], default="gin-paper")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr-decay-step", type=int, default=50)
    parser.add_argument("--lr-decay-gamma", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--contrastive-weight", type=float, default=0.1)
    parser.add_argument("--soft-wl-dim", type=int, default=128)
    parser.add_argument("--soft-wl-alpha", type=float, default=1.0)
    parser.add_argument("--soft-wl-epochs", type=int, default=5)
    parser.add_argument("--soft-wl-samples-per-graph", type=int, default=64)
    parser.add_argument("--soft-wl-negatives", type=int, default=5)
    parser.add_argument("--soft-wl-batch-size", type=int, default=65536)
    parser.add_argument("--soft-wl-lr", type=float, default=0.01)
    parser.add_argument("--soft-wl-temperature", type=float, default=1.0)
    parser.add_argument("--soft-wl-weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--soft-wl-init-mode", choices=["normal", "equal", "simplex", "orthogonal"], default="normal")
    parser.add_argument("--jobs", type=int, default=15)
    parser.add_argument("--cuda-devices", type=str, default="1,0")
    parser.add_argument("--threads-per-worker", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-cuda", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir = args.results_dir / args.run_name
    run_root = args.out_dir / "runs"
    seeds = args.seeds if args.seeds is not None else [args.base_seed + offset for offset in range(args.num_seeds)]
    tasks = [
        Task(int(seed), f"seed_{int(seed)}", run_root / f"seed_{int(seed)}", build_command(args, int(seed), f"seed_{int(seed)}", run_root))
        for seed in seeds
    ]
    rows: list[dict] = []
    write_outputs(args, tasks, rows)
    cuda_devices = parse_cuda_devices(args.cuda_devices)
    workers = max(1, min(args.jobs, len(tasks)))
    print(f"Running {len(tasks)} DGCNN seed tasks with workers={workers}, cuda_devices={cuda_devices}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {}
        for idx, task in enumerate(tasks):
            cuda_device = cuda_devices[idx % len(cuda_devices)] if cuda_devices else None
            futures[executor.submit(run_task, args, task, cuda_device)] = (task, cuda_device)
        for done, future in enumerate(as_completed(futures), start=1):
            task, cuda_device = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                row = result_row(task, "failed", str(exc))
            rows.append(row)
            write_outputs(args, tasks, rows)
            print(f"{done}/{len(tasks)} seed={task.seed} status={row['status']} cuda={cuda_device}", flush=True)
    write_outputs(args, tasks, rows)


if __name__ == "__main__":
    main()
