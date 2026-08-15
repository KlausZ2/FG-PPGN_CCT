#!/usr/bin/env python3
"""Run thresholded soft-WL, hard-WL, and GIN mask comparisons."""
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
from pathlib import Path

import numpy as np
from torch_geometric.datasets import TUDataset


DATASETS = ["MUTAG", "PTC_MR", "ENZYMES", "IMDB-BINARY", "BZR", "COX2", "DHFR"]


def safe_name(value: str) -> str:
    return value.lower().replace("-", "_")


def mask_name(mask: tuple[int, ...]) -> str:
    if not mask:
        return "no_mask"
    return "mask_" + "_".join(str(int(item)) for item in mask)


def parse_cuda_devices(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def label_count(data_root: Path, dataset_name: str) -> int:
    dataset = TUDataset(root=str(data_root), name=dataset_name)
    return int(dataset.num_features)


def total_combinations(n: int, min_size: int, max_size: int) -> int:
    return sum(math.comb(n, size) for size in range(min_size, max_size + 1))


def make_masks(dataset_name: str, num_labels: int, *, random_trials: int, seed: int) -> list[tuple[str, tuple[int, ...]]]:
    masks: list[tuple[str, tuple[int, ...]]] = [("none", tuple())]
    if num_labels <= 2:
        return masks

    labels = list(range(num_labels))
    min_size = 1
    max_size = num_labels - 2
    if dataset_name == "ENZYMES":
        for size in range(min_size, max_size + 1):
            for mask in itertools.combinations(labels, size):
                masks.append(("exhaustive", tuple(mask)))
        return masks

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
            raise RuntimeError(f"could not sample {random_trials} unique masks for {dataset_name}")
        size = rng.randint(min_size, max_size)
        sampled.add(tuple(sorted(rng.sample(labels, size))))
    masks.extend(("random", mask) for mask in sorted(sampled, key=lambda item: (len(item), item)))
    return masks


def command_common(args: argparse.Namespace, dataset_name: str, run_name: str) -> list[str]:
    return [
        sys.executable,
        str(args.train_script),
        "--datasets",
        dataset_name,
        "--data-root",
        str(args.data_root),
        "--results-dir",
        str(args.results_dir),
        "--epochs",
        str(args.epochs),
        "--cv-folds",
        str(args.cv_folds),
        "--cv-protocol",
        args.cv_protocol,
        "--batch-size",
        str(args.batch_size),
        "--run-name",
        run_name,
        "--models",
        "gin",
        "--feature-policy",
        args.feature_policy,
        "--pooling",
        args.pooling,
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
        "--seed",
        str(args.seed),
        "--no-figure4",
    ]


def append_mask_args(cmd: list[str], mask: tuple[int, ...], name: str) -> None:
    cmd.extend(["--node-label-mask-name", name])
    if mask:
        cmd.extend(["--node-label-mask", *[str(int(item)) for item in mask]])


def baseline_run_name(args: argparse.Namespace, dataset_name: str, mask: tuple[int, ...]) -> str:
    return f"{args.run_name}_{safe_name(dataset_name)}_gin_{mask_name(mask)}"


def sweep_run_name(args: argparse.Namespace, dataset_name: str, mask: tuple[int, ...], match_mode: str) -> str:
    return f"{args.run_name}_{safe_name(dataset_name)}_{match_mode}_{mask_name(mask)}"


def hard_fixed_run_name(args: argparse.Namespace, dataset_name: str, mask: tuple[int, ...], h1: int, h2: int) -> str:
    suffix = f"_h3_{int(args.h3)}" if 3 in getattr(args, "wl_orders", []) else ""
    return f"{args.run_name}_{safe_name(dataset_name)}_hard_softbest_h1_{h1}_h2_{h2}{suffix}_{mask_name(mask)}"


def soft_fixed_run_name(args: argparse.Namespace, dataset_name: str, mask: tuple[int, ...], h1: int, h2: int) -> str:
    suffix = f"_h3_{int(args.h3)}" if 3 in getattr(args, "wl_orders", []) else ""
    return f"{args.run_name}_{safe_name(dataset_name)}_soft_nomaskbest_h1_{h1}_h2_{h2}{suffix}_{mask_name(mask)}"


def build_baseline_command(args: argparse.Namespace, dataset_name: str, mask: tuple[int, ...]) -> tuple[str, list[str]]:
    run_name = baseline_run_name(args, dataset_name, mask)
    cmd = command_common(args, dataset_name, run_name)
    cmd.extend(["--mode", "baseline", "--node-label-mask-scope", "both"])
    append_mask_args(cmd, mask, mask_name(mask))
    if args.no_cuda:
        cmd.append("--no-cuda")
    return run_name, cmd


def build_hard_fixed_command(
    args: argparse.Namespace,
    dataset_name: str,
    mask: tuple[int, ...],
    h1: int,
    h2: int,
    h3: int | None = None,
) -> tuple[str, list[str]]:
    run_name = hard_fixed_run_name(args, dataset_name, mask, h1, h2)
    cmd = command_common(args, dataset_name, run_name)
    cmd.extend(
        [
            "--mode",
            "wlcl",
            "--node-label-mask-scope",
            "both",
            "--wl-orders",
            *[str(int(order)) for order in args.wl_orders],
            "--h1",
            str(h1),
            "--h2",
            str(h2),
            "--wl-match-mode",
            "hard",
            "--contrastive-weight",
            "0.1",
        ]
    )
    if 3 in args.wl_orders:
        cmd.extend(["--h3", str(int(h3 if h3 is not None else args.h3))])
        cmd.extend(["--max-3wl-nodes", str(args.max_3wl_nodes)])
        cmd.extend(["--max-3wl-work", str(args.max_3wl_work)])
        if args.partial_3wl_node_threshold > 0:
            cmd.extend(["--partial-3wl-node-threshold", str(args.partial_3wl_node_threshold)])
    append_mask_args(cmd, mask, mask_name(mask))
    if args.no_cuda:
        cmd.append("--no-cuda")
    return run_name, cmd


def build_soft_fixed_command(
    args: argparse.Namespace,
    dataset_name: str,
    mask: tuple[int, ...],
    h1: int,
    h2: int,
    h3: int | None = None,
) -> tuple[str, list[str]]:
    run_name = soft_fixed_run_name(args, dataset_name, mask, h1, h2)
    cmd = command_common(args, dataset_name, run_name)
    cmd.extend(
        [
            "--mode",
            "wlcl",
            "--node-label-mask-scope",
            "both",
            "--wl-orders",
            *[str(int(order)) for order in args.wl_orders],
            "--h1",
            str(h1),
            "--h2",
            str(h2),
            "--wl-match-mode",
            "soft",
            "--contrastive-weight",
            "0.1",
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
        ]
    )
    if 3 in args.wl_orders:
        cmd.extend(["--h3", str(int(h3 if h3 is not None else args.h3))])
        cmd.extend(["--max-3wl-nodes", str(args.max_3wl_nodes)])
        cmd.extend(["--max-3wl-work", str(args.max_3wl_work)])
        if args.partial_3wl_node_threshold > 0:
            cmd.extend(["--partial-3wl-node-threshold", str(args.partial_3wl_node_threshold)])
    append_mask_args(cmd, mask, mask_name(mask))
    if args.no_cuda:
        cmd.append("--no-cuda")
    return run_name, cmd


def build_sweep_command(
    args: argparse.Namespace,
    dataset_name: str,
    mask: tuple[int, ...],
    match_mode: str,
) -> tuple[str, list[str]]:
    run_name = sweep_run_name(args, dataset_name, mask, match_mode)
    cmd = [
        sys.executable,
        str(args.h_sweep_script),
        "--datasets",
        dataset_name,
        "--data-root",
        str(args.data_root),
        "--results-dir",
        str(args.results_dir),
        "--run-name",
        run_name,
        "--min-h",
        str(args.min_h),
        "--max-h",
        str(args.max_h),
        "--epochs",
        str(args.epochs),
        "--cv-folds",
        str(args.cv_folds),
        "--cv-protocol",
        args.cv_protocol,
        "--batch-size",
        str(args.batch_size),
        "--hidden-dim",
        str(args.hidden_dim),
        "--num-layers",
        str(args.num_layers),
        "--dropout",
        str(args.dropout),
        "--pooling",
        args.pooling,
        "--feature-policy",
        args.feature_policy,
        "--lr",
        str(args.lr),
        "--lr-decay-step",
        str(args.lr_decay_step),
        "--lr-decay-gamma",
        str(args.lr_decay_gamma),
        "--weight-decay",
        str(args.weight_decay),
        "--seed",
        str(args.seed),
        "--wl-orders",
        *[str(int(order)) for order in args.wl_orders],
        "--wl-match-mode",
        match_mode,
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
        "--node-label-mask-scope",
        "both",
        "--node-label-mask-name",
        mask_name(mask),
    ]
    if args.no_cuda:
        cmd.extend(["--no-cuda", "--soft-wl-device", "cpu"])
    else:
        cmd.extend(["--soft-wl-device", "cuda" if match_mode == "soft" else "auto"])
    if 3 in args.wl_orders:
        cmd.extend(["--h3", str(args.h3)])
        cmd.extend(["--max-3wl-nodes", str(args.max_3wl_nodes)])
        cmd.extend(["--max-3wl-work", str(args.max_3wl_work)])
        if args.partial_3wl_node_threshold > 0:
            cmd.extend(["--partial-3wl-node-threshold", str(args.partial_3wl_node_threshold)])
    if mask:
        cmd.extend(["--node-label-mask", *[str(int(item)) for item in mask]])
    return run_name, cmd


def expected_output(args: argparse.Namespace, task_kind: str, run_name: str) -> Path:
    run_dir = args.results_dir / run_name
    if task_kind in {"gin", "hard", "soft-fixed"}:
        return run_dir / "summary.json"
    return run_dir / "sweep_summary.csv"


def run_command(
    args: argparse.Namespace,
    *,
    task_kind: str,
    run_name: str,
    cmd: list[str],
    cuda_device: str | None,
) -> str:
    out_path = expected_output(args, task_kind, run_name)
    run_dir = args.results_dir / run_name
    if out_path.exists() and not args.force:
        return "reused"

    run_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if cuda_device is not None and not args.no_cuda:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
    if args.threads_per_worker > 0:
        env["OMP_NUM_THREADS"] = str(args.threads_per_worker)
        env["MKL_NUM_THREADS"] = str(args.threads_per_worker)
        env["OPENBLAS_NUM_THREADS"] = str(args.threads_per_worker)

    log_path = run_dir / "runner_subprocess.log"
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '')}\n")
        log.write(f"OMP_NUM_THREADS={env.get('OMP_NUM_THREADS', '')}\n")
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        subprocess.run(cmd, cwd=args.repo_root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return "ran"


def load_baseline(args: argparse.Namespace, dataset_name: str, mask: tuple[int, ...]) -> dict | None:
    path = args.results_dir / baseline_run_name(args, dataset_name, mask) / "summary.json"
    if not path.exists():
        return None
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        if row["variant"] == "baseline":
            return row
    return None


def load_sweep_best(args: argparse.Namespace, dataset_name: str, mask: tuple[int, ...], match_mode: str) -> dict | None:
    path = args.results_dir / sweep_run_name(args, dataset_name, mask, match_mode) / "sweep_summary.csv"
    rows = read_csv(path)
    return rows[0] if rows else None


def load_hard_fixed(args: argparse.Namespace, dataset_name: str, mask: tuple[int, ...], h1: int, h2: int) -> dict | None:
    path = args.results_dir / hard_fixed_run_name(args, dataset_name, mask, h1, h2) / "summary.json"
    if not path.exists():
        return None
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        if row["variant"] == "wlcl":
            return row
    return None


def load_soft_fixed(args: argparse.Namespace, dataset_name: str, mask: tuple[int, ...], h1: int, h2: int) -> dict | None:
    path = args.results_dir / soft_fixed_run_name(args, dataset_name, mask, h1, h2) / "summary.json"
    if not path.exists():
        return None
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        if row["variant"] == "wlcl":
            return row
    return None


def float_or_nan(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def summarize_mode(rows: list[dict], prefix: str) -> dict:
    if not rows:
        return {
            f"{prefix}_median_acc": float("nan"),
            f"{prefix}_best_mask": "",
            f"{prefix}_best_h1": "",
            f"{prefix}_best_h2": "",
            f"{prefix}_best_h3": "",
            f"{prefix}_best_acc": float("nan"),
            f"{prefix}_best_std": float("nan"),
        }
    values = np.asarray([float(row[f"{prefix}_acc"]) for row in rows], dtype=float)
    best = max(rows, key=lambda row: (float(row[f"{prefix}_acc"]), -float(row[f"{prefix}_std"])))
    return {
        f"{prefix}_median_acc": float(np.median(values)),
        f"{prefix}_best_mask": best["mask_labels"],
        f"{prefix}_best_h1": best.get(f"{prefix}_h1", ""),
        f"{prefix}_best_h2": best.get(f"{prefix}_h2", ""),
        f"{prefix}_best_h3": best.get(f"{prefix}_h3", ""),
        f"{prefix}_best_acc": float(best[f"{prefix}_acc"]),
        f"{prefix}_best_std": float(best[f"{prefix}_std"]),
    }


def no_mask_soft_configs(args: argparse.Namespace) -> tuple[dict[str, dict], list[str]]:
    configs: dict[str, dict] = {}
    missing: list[str] = []
    for dataset_name in args.datasets:
        soft = load_sweep_best(args, dataset_name, tuple(), "soft")
        if soft is None:
            missing.append(dataset_name)
            continue
        configs[dataset_name] = {
            "mask": tuple(),
            "h1": int(soft["best_h1"]),
            "h2": int(soft["best_h2"]),
            "h3": int(soft.get("best_h3") or args.h3) if 3 in args.wl_orders else "",
            "acc": float_or_nan(soft.get("best_test_acc_mean")),
            "std": float_or_nan(soft.get("best_test_acc_std")),
            "run_dir": str(args.results_dir / sweep_run_name(args, dataset_name, tuple(), "soft")),
        }
    return configs, missing


def load_soft_result(
    args: argparse.Namespace,
    dataset_name: str,
    mask: tuple[int, ...],
    no_mask_configs: dict[str, dict],
) -> dict | None:
    if not mask:
        return no_mask_configs.get(dataset_name)

    config = no_mask_configs.get(dataset_name)
    if config is None:
        return None
    h1 = int(config["h1"])
    h2 = int(config["h2"])
    soft = load_soft_fixed(args, dataset_name, mask, h1, h2)
    if soft is None:
        return None
    return {
        "mask": mask,
        "h1": h1,
        "h2": h2,
        "h3": int(config.get("h3") or args.h3) if 3 in args.wl_orders else "",
        "acc": float_or_nan(soft.get("test_acc_mean")),
        "std": float_or_nan(soft.get("test_acc_std")),
        "run_dir": str(args.results_dir / soft_fixed_run_name(args, dataset_name, mask, h1, h2)),
    }


def soft_best_masks(
    args: argparse.Namespace,
    mask_plan: dict[str, list[tuple[str, tuple[int, ...]]]],
) -> tuple[dict[str, tuple[int, ...]], dict[str, list[tuple[int, ...]]]]:
    configs, missing = soft_best_configs(args, mask_plan)
    best_masks: dict[str, tuple[int, ...]] = {}
    for dataset_name, config in configs.items():
        best_masks[dataset_name] = config["mask"]
    return best_masks, missing


def soft_best_configs(
    args: argparse.Namespace,
    mask_plan: dict[str, list[tuple[str, tuple[int, ...]]]],
) -> tuple[dict[str, dict], dict[str, list[tuple[int, ...]]]]:
    no_mask_configs, missing_no_mask = no_mask_soft_configs(args)
    missing_no_mask_set = set(missing_no_mask)
    configs: dict[str, dict] = {}
    missing: dict[str, list[tuple[int, ...]]] = {}
    for dataset_name, masks in mask_plan.items():
        candidates: list[tuple[float, float, tuple[int, ...], int, int, float]] = []
        missing[dataset_name] = []
        if dataset_name in missing_no_mask_set:
            missing[dataset_name] = [mask for _, mask in masks]
            continue

        for _, mask in masks:
            soft = load_soft_result(args, dataset_name, mask, no_mask_configs)
            if soft is None:
                missing[dataset_name].append(mask)
                continue
            acc = float_or_nan(soft.get("acc"))
            std = float_or_nan(soft.get("std"))
            candidates.append((acc, -std, mask, int(soft["h1"]), int(soft["h2"]), std))
        if candidates:
            acc, neg_std, mask, h1, h2, std = max(candidates, key=lambda item: (item[0], item[1]))
            configs[dataset_name] = {
                "mask": mask,
                "h1": int(h1),
                "h2": int(h2),
                "h3": int(no_mask_configs[dataset_name].get("h3") or args.h3) if 3 in args.wl_orders else "",
                "acc": float(acc),
                "std": float(std),
            }
    return configs, missing


def aggregate(args: argparse.Namespace, mask_plan: dict[str, list[tuple[str, tuple[int, ...]]]]) -> tuple[list[dict], list[dict]]:
    detail_rows: list[dict] = []
    summary_rows: list[dict] = []
    no_mask_configs, _ = no_mask_soft_configs(args)
    best_soft_configs, _ = soft_best_configs(args, mask_plan)
    comparison_mask_policy = getattr(args, "comparison_mask_policy", "soft-best")
    for dataset_name in args.datasets:
        masks = mask_plan[dataset_name]
        comparison_mask = best_soft_configs.get(dataset_name, {}).get("mask", tuple())
        for mask_kind, mask in masks:
            compare_this_mask = comparison_mask_policy == "all" or mask == tuple() or (
                bool(comparison_mask) and mask == comparison_mask
            )
            baseline = load_baseline(args, dataset_name, mask) if compare_this_mask else None
            soft = load_soft_result(args, dataset_name, mask, no_mask_configs)
            hard = None
            hard_h1 = ""
            hard_h2 = ""
            hard_h3 = ""
            if soft is not None:
                if compare_this_mask:
                    hard_h1 = int(soft["h1"])
                    hard_h2 = int(soft["h2"])
                    hard_h3 = int(soft.get("h3") or args.h3) if 3 in args.wl_orders else ""
                    hard = load_hard_fixed(args, dataset_name, mask, hard_h1, hard_h2)
            row = {
                "dataset": dataset_name,
                "mask_kind": mask_kind,
                "mask_size": len(mask),
                "mask_labels": json.dumps(list(mask)),
                "gin_acc": float_or_nan(baseline.get("test_acc_mean") if baseline else None),
                "gin_std": float_or_nan(baseline.get("test_acc_std") if baseline else None),
                "soft_h1": int(soft["h1"]) if soft else "",
                "soft_h2": int(soft["h2"]) if soft else "",
                "soft_h3": int(soft.get("h3") or args.h3) if soft and 3 in args.wl_orders else "",
                "soft_acc": float_or_nan(soft.get("acc") if soft else None),
                "soft_std": float_or_nan(soft.get("std") if soft else None),
                "hard_h1": hard_h1,
                "hard_h2": hard_h2,
                "hard_h3": hard_h3,
                "hard_acc": float_or_nan(hard.get("test_acc_mean") if hard else None),
                "hard_std": float_or_nan(hard.get("test_acc_std") if hard else None),
                "gin_run_dir": str(args.results_dir / baseline_run_name(args, dataset_name, mask)) if compare_this_mask else "",
                "soft_run_dir": soft.get("run_dir", "") if soft else "",
                "hard_run_dir": (
                    str(args.results_dir / hard_fixed_run_name(args, dataset_name, mask, int(hard_h1), int(hard_h2)))
                    if hard_h1 != "" and hard_h2 != ""
                    else ""
                ),
            }
            detail_rows.append(row)

        dataset_rows = [row for row in detail_rows if row["dataset"] == dataset_name]
        no_mask = next(row for row in dataset_rows if row["mask_kind"] == "none")
        masked_rows = [row for row in dataset_rows if row["mask_kind"] != "none"]
        comparison_mask_labels = json.dumps(list(comparison_mask))
        if comparison_mask_policy == "all":
            gin_masked = [row for row in masked_rows if math.isfinite(float(row["gin_acc"]))]
            hard_masked = [row for row in masked_rows if math.isfinite(float(row["hard_acc"]))]
        else:
            gin_masked = [
                row
                for row in masked_rows
                if row["mask_labels"] == comparison_mask_labels and math.isfinite(float(row["gin_acc"]))
            ]
            hard_masked = [
                row
                for row in masked_rows
                if row["mask_labels"] == comparison_mask_labels and math.isfinite(float(row["hard_acc"]))
            ]
        soft_masked = [row for row in masked_rows if math.isfinite(float(row["soft_acc"]))]

        gin_summary = summarize_mode(
            [
                {
                    "mask_labels": row["mask_labels"],
                    "gin_acc": row["gin_acc"],
                    "gin_std": row["gin_std"],
                }
                for row in gin_masked
            ],
            "gin",
        )
        soft_summary = summarize_mode(soft_masked, "soft")
        hard_summary = summarize_mode(hard_masked, "hard")
        summary_rows.append(
            {
                "dataset": dataset_name,
                "label_count": args.label_counts[dataset_name],
                "mask_policy": "none" if len(masks) == 1 else ("exhaustive" if dataset_name == "ENZYMES" else "random"),
                "total_masks_including_no_mask": len(masks),
                "completed_gin": sum(math.isfinite(float(row["gin_acc"])) for row in dataset_rows),
                "completed_soft": sum(math.isfinite(float(row["soft_acc"])) for row in dataset_rows),
                "completed_hard": sum(math.isfinite(float(row["hard_acc"])) for row in dataset_rows),
                "comparison_mask_source": "all_masks_per_method_best"
                if comparison_mask_policy == "all"
                else "soft_best",
                "comparison_mask": comparison_mask_labels,
                "gin_baseline_acc": no_mask["gin_acc"],
                "gin_baseline_std": no_mask["gin_std"],
                **gin_summary,
                "soft_no_mask_h1": no_mask["soft_h1"],
                "soft_no_mask_h2": no_mask["soft_h2"],
                "soft_no_mask_h3": no_mask["soft_h3"],
                "soft_no_mask_acc": no_mask["soft_acc"],
                "soft_no_mask_std": no_mask["soft_std"],
                **soft_summary,
                "hard_no_mask_h1": no_mask["hard_h1"],
                "hard_no_mask_h2": no_mask["hard_h2"],
                "hard_no_mask_h3": no_mask["hard_h3"],
                "hard_no_mask_acc": no_mask["hard_acc"],
                "hard_no_mask_std": no_mask["hard_std"],
                **hard_summary,
            }
        )
    return detail_rows, summary_rows


def write_markdown(path: Path, args: argparse.Namespace, summary_rows: list[dict]) -> None:
    comparison_mask_policy = getattr(args, "comparison_mask_policy", "soft-best")

    def h_display(row: dict, prefix: str) -> str:
        h1 = row.get(f"{prefix}_h1", "")
        h2 = row.get(f"{prefix}_h2", "")
        h3 = row.get(f"{prefix}_h3", "")
        if 3 in args.wl_orders:
            return f"{h1},{h2},{h3}"
        return f"{h1},{h2}"

    lines = [
        "# Thresholded Soft-WL Full Comparison",
        "",
        f"- Datasets: {', '.join(args.datasets)}",
        f"- WL orders: {', '.join(str(order) for order in args.wl_orders)}",
        f"- Soft WL: dim={args.soft_wl_dim}, init={args.soft_wl_init_mode}, alpha={args.soft_wl_alpha}",
        f"- h search: no-mask only, 1-WL h={args.min_h}..{args.max_h} x 2-WL h={args.min_h}..{args.max_h}; mask runs reuse the dataset's no-mask best h.",
    ]
    if 3 in args.wl_orders:
        lines.append(
            f"- 3-WL: fixed h3={args.h3}; "
            f"partial node threshold={'<' + str(args.partial_3wl_node_threshold) if args.partial_3wl_node_threshold > 0 else 'disabled'}."
        )
    if comparison_mask_policy == "all":
        lines.extend(
            [
                "- GIN and hard best-mask columns search the same completed mask plan as soft matching; GIN has no WL h, hard uses the dataset's soft no-mask best h.",
                "",
                "| Dataset | GIN no mask | GIN median mask | GIN best mask | Soft no mask | Soft median mask | Soft best mask | Hard no mask | Hard median mask | Hard best mask |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in summary_rows:
            lines.append(
                f"| {row['dataset']} | "
                f"{float(row['gin_baseline_acc']):.4f} | "
                f"{float(row['gin_median_acc']):.4f} | "
                f"{float(row['gin_best_acc']):.4f} | "
                f"{float(row['soft_no_mask_acc']):.4f} (h={h_display(row, 'soft_no_mask')}) | "
                f"{float(row['soft_median_acc']):.4f} | "
                f"{float(row['soft_best_acc']):.4f} (h={h_display(row, 'soft_best')}) | "
                f"{float(row['hard_no_mask_acc']):.4f} (h={h_display(row, 'hard_no_mask')}) | "
                f"{float(row['hard_median_acc']):.4f} | "
                f"{float(row['hard_best_acc']):.4f} (h={h_display(row, 'hard_best')}) |"
            )
    else:
        lines.extend(
            [
                "- GIN and hard best-mask columns evaluate only the mask selected by the fixed-h soft matching runs.",
                "",
                "| Dataset | GIN no mask | GIN soft-best mask | Soft no mask | Soft median mask | Soft best mask | Hard no mask | Hard soft-best mask |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in summary_rows:
            lines.append(
                f"| {row['dataset']} | "
                f"{float(row['gin_baseline_acc']):.4f} | "
                f"{float(row['gin_best_acc']):.4f} | "
                f"{float(row['soft_no_mask_acc']):.4f} (h={h_display(row, 'soft_no_mask')}) | "
                f"{float(row['soft_median_acc']):.4f} | "
                f"{float(row['soft_best_acc']):.4f} (h={h_display(row, 'soft_best')}) | "
                f"{float(row['hard_no_mask_acc']):.4f} (h={h_display(row, 'hard_no_mask')}) | "
                f"{float(row['hard_best_acc']):.4f} (h={h_display(row, 'hard_best')}) |"
            )
    path.write_text("\n".join(lines), encoding="utf-8")


def checkpoint(args: argparse.Namespace, mask_plan: dict[str, list[tuple[str, tuple[int, ...]]]]) -> None:
    detail_rows, summary_rows = aggregate(args, mask_plan)
    parent = args.results_dir / args.run_name
    write_csv(parent / "full_mask_results.partial.csv", detail_rows)
    write_csv(parent / "full_comparison_summary.partial.csv", summary_rows)
    write_markdown(parent / "THRESHOLD_FULL_COMPARISON.partial.md", args, summary_rows)


def run_tasks(
    args: argparse.Namespace,
    *,
    stage_name: str,
    tasks: list[tuple[str, str, str, tuple[int, ...], list[str]]],
    cuda_devices: list[str],
    mask_plan: dict[str, list[tuple[str, tuple[int, ...]]]],
) -> None:
    if not tasks:
        print(f"{stage_name}: no tasks", flush=True)
        return
    completed = 0
    max_workers = max(1, min(int(args.jobs), len(tasks)))
    print(f"{stage_name}: total_tasks={len(tasks)} workers={max_workers}", flush=True)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for task_idx, (task_kind, run_name, dataset, mask, cmd) in enumerate(tasks):
            cuda_device = cuda_devices[task_idx % len(cuda_devices)] if cuda_devices else None
            future = executor.submit(
                run_command,
                args,
                task_kind=task_kind,
                run_name=run_name,
                cmd=cmd,
                cuda_device=cuda_device,
            )
            futures[future] = (task_kind, run_name, dataset, mask, cuda_device)

        for future in as_completed(futures):
            task_kind, run_name, dataset, mask, cuda_device = futures[future]
            status = future.result()
            completed += 1
            print(
                f"{stage_name} {completed}/{len(tasks)} {status}: {dataset}/{task_kind}/{mask_name(mask)} "
                f"cuda={cuda_device or 'default'}",
                flush=True,
            )
            if completed % max(1, args.checkpoint_every) == 0:
                checkpoint(args, mask_plan)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data-root", type=Path, default=Path("data/TUDataset"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/gin_gine_wl"))
    parser.add_argument("--run-name", type=str, default="threshold_soft_full_7datasets_5fold_50ep")
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--random-masks", type=int, default=50)
    parser.add_argument("--min-h", type=int, default=1)
    parser.add_argument("--max-h", type=int, default=7)
    parser.add_argument("--wl-orders", nargs="*", type=int, default=[1, 2])
    parser.add_argument("--h3", type=int, default=1)
    parser.add_argument("--max-3wl-nodes", type=int, default=49)
    parser.add_argument("--max-3wl-work", type=int, default=0)
    parser.add_argument("--partial-3wl-node-threshold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-protocol", choices=["nested", "paper"], default="nested")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--pooling", choices=["auto", "add", "mean"], default="auto")
    parser.add_argument("--feature-policy", choices=["auto", "gin-paper", "degree", "constant", "provided"], default="gin-paper")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr-decay-step", type=int, default=50)
    parser.add_argument("--lr-decay-gamma", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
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
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--cuda-devices", type=str, default="")
    parser.add_argument("--threads-per-worker", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--comparison-mask-policy", choices=["soft-best", "all"], default="soft-best")
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.min_h < 1 or args.max_h < args.min_h:
        raise ValueError("--min-h/--max-h must define a positive increasing range")
    args.repo_root = args.repo_root.resolve()
    args.data_root = (args.repo_root / args.data_root).resolve()
    args.results_dir = (args.repo_root / args.results_dir).resolve()
    args.train_script = args.repo_root / "scripts" / "train_gin_gine_wl_node_labels.py"
    args.h_sweep_script = args.repo_root / "scripts" / "run_soft_wl_h_sweep.py"
    args.datasets = list(args.datasets)
    args.wl_orders = sorted(dict.fromkeys(int(order) for order in args.wl_orders))
    unsupported = [order for order in args.wl_orders if order not in {1, 2, 3}]
    if unsupported:
        raise ValueError(f"unsupported WL orders: {unsupported}")
    if 1 not in args.wl_orders or 2 not in args.wl_orders:
        raise ValueError("--wl-orders must include 1 and 2 for this threshold setup")
    args.label_counts = {dataset: label_count(args.data_root, dataset) for dataset in args.datasets}
    parent = args.results_dir / args.run_name
    parent.mkdir(parents=True, exist_ok=True)

    mask_plan = {
        dataset: make_masks(
            dataset,
            args.label_counts[dataset],
            random_trials=args.random_masks,
            seed=args.seed + idx * 1009,
        )
        for idx, dataset in enumerate(args.datasets)
    }
    (parent / "mask_plan.json").write_text(
        json.dumps(
            {
                dataset: [
                    {"kind": kind, "mask": list(mask), "name": mask_name(mask)}
                    for kind, mask in masks
                ]
                for dataset, masks in mask_plan.items()
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    soft_h_search_tasks: list[tuple[str, str, str, tuple[int, ...], list[str]]] = []
    for dataset in args.datasets:
        run_name, cmd = build_sweep_command(args, dataset, tuple(), "soft")
        soft_h_search_tasks.append(("soft-h-search", run_name, dataset, tuple(), cmd))

    cuda_devices = parse_cuda_devices(args.cuda_devices)
    fixed_mask_tasks_planned = sum(max(0, len(masks) - 1) for masks in mask_plan.values())
    print(
        f"datasets={args.datasets}; label_counts={args.label_counts}; "
        f"soft_no_mask_h_search_tasks={len(soft_h_search_tasks)}; "
        f"soft_fixed_mask_tasks_planned={fixed_mask_tasks_planned}; "
        f"comparison_mask_policy={args.comparison_mask_policy}; "
        f"wl_orders={args.wl_orders}; h3={args.h3}; partial_3wl_node_threshold={args.partial_3wl_node_threshold}; "
        f"jobs={args.jobs}; cuda_devices={cuda_devices or ['default/cpu']}; "
        f"threads/job={args.threads_per_worker}",
        flush=True,
    )
    for dataset, masks in mask_plan.items():
        print(f"{dataset}: {len(masks)} masks including no-mask", flush=True)
    if args.dry_run:
        checkpoint(args, mask_plan)
        return

    run_tasks(
        args,
        stage_name="soft-no-mask-h-search",
        tasks=soft_h_search_tasks,
        cuda_devices=cuda_devices,
        mask_plan=mask_plan,
    )
    checkpoint(args, mask_plan)

    no_mask_configs, missing_no_mask = no_mask_soft_configs(args)
    if missing_no_mask:
        raise RuntimeError(f"soft no-mask h search incomplete for datasets: {missing_no_mask}")
    (parent / "soft_no_mask_best_h.json").write_text(
        json.dumps(
            {
                dataset: {
                    "h1": int(config["h1"]),
                    "h2": int(config["h2"]),
                    "h3": int(config["h3"]) if config.get("h3") != "" else "",
                    "soft_no_mask_acc": float(config["acc"]),
                    "soft_no_mask_std": float(config["std"]),
                }
                for dataset, config in no_mask_configs.items()
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    soft_mask_tasks: list[tuple[str, str, str, tuple[int, ...], list[str]]] = []
    for dataset in args.datasets:
        config = no_mask_configs[dataset]
        h1 = int(config["h1"])
        h2 = int(config["h2"])
        h3 = int(config.get("h3") or args.h3) if 3 in args.wl_orders else None
        for _, mask in mask_plan[dataset]:
            if not mask:
                continue
            run_name, cmd = build_soft_fixed_command(args, dataset, mask, h1, h2, h3)
            soft_mask_tasks.append(("soft-fixed", run_name, dataset, mask, cmd))

    run_tasks(
        args,
        stage_name="soft-mask-fixed",
        tasks=soft_mask_tasks,
        cuda_devices=cuda_devices,
        mask_plan=mask_plan,
    )
    checkpoint(args, mask_plan)

    best_configs, missing = soft_best_configs(args, mask_plan)
    incomplete = {dataset: masks for dataset, masks in missing.items() if masks}
    if incomplete:
        summary = {dataset: len(masks) for dataset, masks in incomplete.items()}
        raise RuntimeError(f"soft fixed-mask search incomplete; missing soft results: {summary}")

    comparison_tasks: list[tuple[str, str, str, tuple[int, ...], list[str]]] = []
    for dataset in args.datasets:
        if args.comparison_mask_policy == "all":
            selected_masks = [mask for _, mask in mask_plan[dataset]]
        else:
            selected_masks = [tuple()]
            best_mask = best_configs.get(dataset, {}).get("mask", tuple())
            if best_mask and best_mask not in selected_masks:
                selected_masks.append(best_mask)
        for mask in selected_masks:
            config = no_mask_configs[dataset] if args.comparison_mask_policy == "all" or not mask else best_configs.get(dataset)
            if config is None:
                raise RuntimeError(f"missing soft config for {dataset}/{mask_name(mask)}")
            h1 = int(config["h1"])
            h2 = int(config["h2"])
            h3 = int(config.get("h3") or args.h3) if 3 in args.wl_orders else None
            run_name, cmd = build_baseline_command(args, dataset, mask)
            comparison_tasks.append(("gin", run_name, dataset, mask, cmd))
            run_name, cmd = build_hard_fixed_command(args, dataset, mask, h1, h2, h3)
            comparison_tasks.append(("hard", run_name, dataset, mask, cmd))

    (parent / "soft_best_masks.json").write_text(
        json.dumps(
            {
                dataset: {
                    "mask": list(config["mask"]),
                    "h1": int(config["h1"]),
                    "h2": int(config["h2"]),
                    "h3": int(config["h3"]) if config.get("h3") != "" else "",
                    "soft_acc": float(config["acc"]),
                    "soft_std": float(config["std"]),
                }
                for dataset, config in best_configs.items()
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    run_tasks(
        args,
        stage_name="comparison-all-masks" if args.comparison_mask_policy == "all" else "comparison-on-soft-best",
        tasks=comparison_tasks,
        cuda_devices=cuda_devices,
        mask_plan=mask_plan,
    )

    detail_rows, summary_rows = aggregate(args, mask_plan)
    write_csv(parent / "full_mask_results.csv", detail_rows)
    write_csv(parent / "full_comparison_summary.csv", summary_rows)
    (parent / "full_mask_results.json").write_text(json.dumps(detail_rows, indent=2), encoding="utf-8")
    write_markdown(parent / "THRESHOLD_FULL_COMPARISON.md", args, summary_rows)
    print(f"Saved details to {parent / 'full_mask_results.csv'}")
    print(f"Saved summary to {parent / 'full_comparison_summary.csv'}")
    print(f"Saved report to {parent / 'THRESHOLD_FULL_COMPARISON.md'}")


if __name__ == "__main__":
    main()
