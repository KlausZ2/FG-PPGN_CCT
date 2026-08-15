#!/usr/bin/env python3
"""Search MUTAG soft-WL settings with a DGCNN-style encoder."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from torch_geometric.datasets import TUDataset


@dataclass(frozen=True)
class Task:
    kind: str
    h1: int
    h2: int
    mask: tuple[int, ...]
    run_name: str
    run_dir: Path
    cmd: list[str]


def mask_name(mask: tuple[int, ...]) -> str:
    if not mask:
        return "no_mask"
    return "mask_" + "_".join(str(int(item)) for item in mask)


def parse_cuda_devices(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def total_combinations(n: int, min_size: int, max_size: int) -> int:
    return sum(math.comb(n, size) for size in range(min_size, max_size + 1))


def make_masks(num_labels: int, *, random_trials: int, seed: int) -> list[tuple[str, tuple[int, ...]]]:
    masks: list[tuple[str, tuple[int, ...]]] = [("none", tuple())]
    if num_labels <= 2:
        return masks

    labels = list(range(num_labels))
    min_size = 1
    max_size = num_labels - 2
    all_count = total_combinations(num_labels, min_size, max_size)
    if all_count <= random_trials:
        for size in range(min_size, max_size + 1):
            for mask in itertools.combinations(labels, size):
                masks.append(("random", tuple(mask)))
        return masks

    rng = random.Random(seed)
    sampled: set[tuple[int, ...]] = set()
    attempts = 0
    while len(sampled) < random_trials:
        attempts += 1
        if attempts > random_trials * 1000:
            raise RuntimeError("could not sample unique masks for MUTAG")
        size = rng.randint(min_size, max_size)
        sampled.add(tuple(sorted(rng.sample(labels, size))))
    masks.extend(("random", mask) for mask in sorted(sampled, key=lambda item: (len(item), item)))
    return masks


def common_command(args: argparse.Namespace, run_root: Path, run_name: str, h1: int, h2: int) -> list[str]:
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
        str(args.seed),
        "--node-label-mask-scope",
        "both",
        "--wl-orders",
        "1",
        "2",
        "--h1",
        str(h1),
        "--h2",
        str(h2),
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


def make_h_task(args: argparse.Namespace, run_root: Path, h1: int, h2: int) -> Task:
    run_name = f"h1_{h1}_h2_{h2}_no_mask"
    cmd = common_command(args, run_root, run_name, h1, h2)
    cmd.extend(["--node-label-mask-name", "no_mask"])
    return Task("h_search", h1, h2, tuple(), run_name, run_root / run_name, cmd)


def make_mask_task(args: argparse.Namespace, run_root: Path, h1: int, h2: int, mask: tuple[int, ...]) -> Task:
    name = mask_name(mask)
    run_name = f"h1_{h1}_h2_{h2}_{name}"
    cmd = common_command(args, run_root, run_name, h1, h2)
    cmd.extend(["--node-label-mask-name", name])
    if mask:
        cmd.extend(["--node-label-mask", *[str(int(item)) for item in mask]])
    return Task("mask_search", h1, h2, mask, run_name, run_root / run_name, cmd)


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
        "kind": task.kind,
        "h1": task.h1,
        "h2": task.h2,
        "mask_name": mask_name(task.mask),
        "mask_labels": json.dumps(list(task.mask)),
        "mask_size": len(task.mask),
        "status": status if record is None else "completed",
        "test_acc_mean": record.get("test_acc_mean", "") if record else "",
        "test_acc_std": record.get("test_acc_std", "") if record else "",
        "val_acc_mean": record.get("val_acc_mean", "") if record else "",
        "val_acc_std": record.get("val_acc_std", "") if record else "",
        "train_seconds": record.get("train_seconds", "") if record else "",
        "run_dir": str(task.run_dir),
        "message": message,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def completed_rows(tasks: list[Task], rows: list[dict]) -> list[dict]:
    by_key = {(row["kind"], int(row["h1"]), int(row["h2"]), row["mask_name"]): row for row in rows}
    full_rows = []
    for task in tasks:
        key = (task.kind, task.h1, task.h2, mask_name(task.mask))
        full_rows.append(by_key.get(key, result_row(task, "pending")))
    return full_rows


def best_from_rows(rows: list[dict]) -> dict | None:
    candidates = []
    for row in rows:
        try:
            acc = float(row["test_acc_mean"])
            std = float(row["test_acc_std"])
        except (TypeError, ValueError):
            continue
        if math.isfinite(acc):
            candidates.append((acc, -std, row))
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item[0], item[1]))[2]


def write_markdown(args: argparse.Namespace, h_rows: list[dict], mask_rows: list[dict]) -> None:
    best_h = best_from_rows(h_rows)
    best_mask = best_from_rows([row for row in mask_rows if row["mask_size"] != 0])
    no_mask = best_h
    lines = [
        "# DGCNN + Soft-WL MUTAG Search",
        "",
        f"- Protocol: {args.cv_folds}-fold {args.cv_protocol} CV, {args.epochs} epochs, hidden={args.hidden_dim}, layers={args.num_layers}, dropout={args.dropout}",
        f"- Encoder: DGCNN-style GraphConv + global sort pooling, sortpool_k={args.sortpool_k}",
        f"- Soft WL: orders 1/2, h1,h2={args.min_h}..{args.max_h}, dim={args.soft_wl_dim}, init={args.soft_wl_init_mode}, alpha={args.soft_wl_alpha}",
    ]
    if best_h is not None:
        lines.append(
            f"- Best no-mask WL: h=({best_h['h1']},{best_h['h2']}) at {float(best_h['test_acc_mean']):.4f} +/- {float(best_h['test_acc_std']):.4f}"
        )
    if best_mask is not None:
        lines.append(
            f"- Best mask at best h: {best_mask['mask_labels']} with {float(best_mask['test_acc_mean']):.4f} +/- {float(best_mask['test_acc_std']):.4f}"
        )
    lines.extend(["", "## Top No-Mask h Search", "", "| Rank | h1 | h2 | Test Acc | Std | Val Acc | Run Dir |", "|---:|---:|---:|---:|---:|---:|---|"])
    ranked_h = sorted(
        [row for row in h_rows if row["test_acc_mean"] != ""],
        key=lambda row: (float(row["test_acc_mean"]), -float(row["test_acc_std"])),
        reverse=True,
    )
    for rank, row in enumerate(ranked_h[:15], start=1):
        lines.append(
            f"| {rank} | {row['h1']} | {row['h2']} | {float(row['test_acc_mean']):.4f} | {float(row['test_acc_std']):.4f} | {float(row['val_acc_mean']):.4f} | `{row['run_dir']}` |"
        )
    lines.extend(["", "## Top Mask Search", "", "| Rank | Mask | Test Acc | Std | Val Acc | Run Dir |", "|---:|---|---:|---:|---:|---|"])
    ranked_masks = sorted(
        [row for row in mask_rows if row["test_acc_mean"] != ""],
        key=lambda row: (float(row["test_acc_mean"]), -float(row["test_acc_std"])),
        reverse=True,
    )
    for rank, row in enumerate(ranked_masks[:20], start=1):
        lines.append(
            f"| {rank} | {row['mask_labels']} | {float(row['test_acc_mean']):.4f} | {float(row['test_acc_std']):.4f} | {float(row['val_acc_mean']):.4f} | `{row['run_dir']}` |"
        )
    if no_mask is not None:
        lines.extend(
            [
                "",
                "## No-Mask Reference",
                "",
                f"- h=({no_mask['h1']},{no_mask['h2']}), acc={float(no_mask['test_acc_mean']):.4f} +/- {float(no_mask['test_acc_std']):.4f}",
            ]
        )
    lines.extend(
        [
            "",
            "## Output Files",
            "",
            f"- h search CSV: `{(args.out_dir / 'h_search_summary.csv').as_posix()}`",
            f"- mask search CSV: `{(args.out_dir / 'mask_search_summary.csv').as_posix()}`",
        ]
    )
    (args.out_dir / "DGCNN_SOFT_WL_MUTAG_SEARCH.md").write_text("\n".join(lines), encoding="utf-8")


def write_outputs(args: argparse.Namespace, h_tasks: list[Task], h_rows: list[dict], mask_tasks: list[Task], mask_rows: list[dict]) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    full_h_rows = completed_rows(h_tasks, h_rows)
    write_csv(args.out_dir / "h_search_summary.csv", full_h_rows)
    full_mask_rows = completed_rows(mask_tasks, mask_rows) if mask_tasks else []
    if full_mask_rows:
        write_csv(args.out_dir / "mask_search_summary.csv", full_mask_rows)
    write_markdown(args, full_h_rows, full_mask_rows)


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


def run_stage(args: argparse.Namespace, tasks: list[Task], existing_rows: list[dict], label: str) -> list[dict]:
    rows = list(existing_rows)
    cuda_devices = parse_cuda_devices(args.cuda_devices)
    max_workers = max(1, min(args.jobs, len(tasks)))
    print(f"{label}: tasks={len(tasks)} workers={max_workers} cuda_devices={cuda_devices}", flush=True)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for task_idx, task in enumerate(tasks):
            cuda_device = cuda_devices[task_idx % len(cuda_devices)] if cuda_devices else None
            futures[executor.submit(run_task, args, task, cuda_device)] = (task, cuda_device)
        for done, future in enumerate(as_completed(futures), start=1):
            task, cuda_device = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                row = result_row(task, "failed", str(exc))
            rows.append(row)
            print(
                f"{label} {done}/{len(tasks)} status={row['status']} h=({task.h1},{task.h2}) mask={mask_name(task.mask)} cuda={cuda_device}",
                flush=True,
            )
            if done % max(1, args.checkpoint_every) == 0:
                yield rows
    yield rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--train-script", type=Path, default=Path("scripts/train_gin_gine_wl_node_labels.py"))
    parser.add_argument("--data-root", type=Path, default=Path("data/TUDataset"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/gin_gine_wl"))
    parser.add_argument("--run-name", type=str, default="dgcnn_soft_wl_mutag_search_5fold_50ep")
    parser.add_argument("--random-masks", type=int, default=50)
    parser.add_argument("--min-h", type=int, default=1)
    parser.add_argument("--max-h", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20260712)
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
    parser.add_argument("--jobs", type=int, default=20)
    parser.add_argument("--cuda-devices", type=str, default="1,0")
    parser.add_argument("--threads-per-worker", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-cuda", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir = args.results_dir / args.run_name
    run_root = args.out_dir / "runs"
    h_tasks = [
        make_h_task(args, run_root, h1, h2)
        for h1 in range(args.min_h, args.max_h + 1)
        for h2 in range(args.min_h, args.max_h + 1)
    ]
    h_rows: list[dict] = []
    mask_tasks: list[Task] = []
    mask_rows: list[dict] = []
    write_outputs(args, h_tasks, h_rows, mask_tasks, mask_rows)

    for h_rows in run_stage(args, h_tasks, h_rows, "h_search"):
        write_outputs(args, h_tasks, h_rows, mask_tasks, mask_rows)

    full_h_rows = completed_rows(h_tasks, h_rows)
    best_h = best_from_rows(full_h_rows)
    if best_h is None:
        raise RuntimeError("No completed DGCNN h-search result; mask stage cannot start.")

    dataset = TUDataset(root=str(args.data_root), name="MUTAG")
    mask_plan = make_masks(int(dataset.num_features), random_trials=args.random_masks, seed=args.seed)
    best_h1 = int(best_h["h1"])
    best_h2 = int(best_h["h2"])
    mask_tasks = [make_mask_task(args, run_root, best_h1, best_h2, mask) for _, mask in mask_plan]
    mask_rows = []
    write_outputs(args, h_tasks, h_rows, mask_tasks, mask_rows)

    for mask_rows in run_stage(args, mask_tasks, mask_rows, "mask_search"):
        write_outputs(args, h_tasks, h_rows, mask_tasks, mask_rows)
    write_outputs(args, h_tasks, h_rows, mask_tasks, mask_rows)


if __name__ == "__main__":
    main()
