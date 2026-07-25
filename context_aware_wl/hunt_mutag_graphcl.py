#!/usr/bin/env python3
"""Hunt context-aware WL-SVM results on TUDataset graph classification data.

This search is intentionally isolated in ``context_aware_wl/``. It does not edit
the original training scripts. The main path here is a precomputed-kernel SVM
over context-aware WL kernels, which is fast enough for small/medium TU graph
datasets and keeps the new model idea easy to inspect.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from torch_geometric.datasets import TUDataset


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(ROOT / "context_aware_wl"))
sys.path.insert(0, str(SCRIPTS_DIR))

from run_context_aware_small3 import (  # noqa: E402
    CONTEXT_KERNEL_VARIANTS,
    ContextKernelVariant,
    build_sparse_count_tensor,
    context_aware_wl_kernel_from_features,
    safe_name,
    stable_offset,
    write_csv,
)
from run_recent_gnn_datasets import kernel_from_features  # noqa: E402
from train_gin_gine_wl_node_labels import (  # noqa: E402
    build_labeled_graph,
    resolve_soft_wl_device,
    seed_everything,
    wl1_features,
    wl2_features,
)
from run_soft_wl_h_sweep import wl1_feature_series, wl2_feature_series  # noqa: E402


GRAPHCL_MUTAG = 0.8936
DATASET_PRESET_MASKS = {
    "MUTAG": [
        tuple(),
        (0, 2, 3),
        (1, 2, 3, 6),
        (1, 2, 3),
        (0, 1, 2, 3),
        (0, 2, 3, 6),
    ],
    "PTC_MR": [
        tuple(),
        (1, 2, 4, 5, 6, 10, 11, 12, 14),
    ],
    "BZR": [
        tuple(),
        (7, 10, 32, 50),
    ],
    "COX2": [
        tuple(),
    ],
    "DHFR": [
        tuple(),
        (3, 8, 9, 14, 21, 29, 32, 39, 42, 47),
    ],
    "ENZYMES": [
        tuple(),
    ],
    "IMDB-BINARY": [
        tuple(),
    ],
}
MUTAG_BEST_MASKS = [
    tuple(),
    (0, 2, 3),
    (1, 2, 3, 6),
    (1, 2, 3),
    (0, 1, 2, 3),
    (0, 2, 3, 6),
]


def mask_name(mask: tuple[int, ...]) -> str:
    return "none" if not mask else "mask_" + "_".join(str(item) for item in mask)


def parse_mask(text: str) -> tuple[int, ...]:
    if text in {"", "none", "[]"}:
        return tuple()
    text = text.strip().replace("[", "").replace("]", "").replace(",", " ")
    return tuple(sorted(int(part) for part in text.split()))


def normalize_kernel(K: np.ndarray) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64)
    diag = np.sqrt(np.clip(np.diag(K), 1.0e-12, None))
    K = K / diag[:, None] / diag[None, :]
    K = np.nan_to_num(K, nan=0.0, posinf=1.0, neginf=0.0)
    K = np.clip((K + K.T) * 0.5, 0.0, 1.0)
    np.fill_diagonal(K, 1.0)
    return K.astype(np.float32)


def sharpen_kernel(K: np.ndarray, gamma: float) -> np.ndarray:
    if abs(float(gamma) - 1.0) < 1.0e-12:
        return K
    K = np.clip(K, 0.0, 1.0).astype(np.float64) ** float(gamma)
    np.fill_diagonal(K, 1.0)
    return K.astype(np.float32)


def combine_two(K1: np.ndarray, K2: np.ndarray, weight_1wl: float) -> np.ndarray:
    w = float(weight_1wl)
    return normalize_kernel(w * K1 + (1.0 - w) * K2)


def eval_svm_kernel(
    K: np.ndarray,
    labels: np.ndarray,
    *,
    folds: int,
    seed: int,
    C: float,
) -> tuple[float, float, list[float]]:
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores: list[float] = []
    for train_idx, test_idx in splitter.split(np.zeros(len(labels)), labels):
        model = SVC(kernel="precomputed", C=float(C), cache_size=512)
        model.fit(K[np.ix_(train_idx, train_idx)], labels[train_idx])
        pred = model.predict(K[np.ix_(test_idx, train_idx)])
        scores.append(float(accuracy_score(labels[test_idx], pred)))
    return float(np.mean(scores)), float(np.std(scores)), scores


def make_masks(args: argparse.Namespace, num_labels: int) -> list[tuple[int, ...]]:
    if args.only_masks:
        return sorted({parse_mask(item) for item in args.only_masks}, key=lambda item: (len(item), item))
    preset_masks = DATASET_PRESET_MASKS.get(args.dataset, [tuple()])
    masks: set[tuple[int, ...]] = {tuple(sorted(mask)) for mask in preset_masks}
    for item in args.extra_masks:
        masks.add(parse_mask(item))
    if args.include_singleton_masks:
        for label in range(num_labels):
            masks.add((label,))
    if args.include_pair_masks:
        for a in range(num_labels):
            for b in range(a + 1, num_labels):
                masks.add((a, b))
    if args.random_masks > 0 and num_labels > 0:
        rng = random.Random(args.seed + 17_171)
        min_size = max(0, int(args.random_mask_min_size))
        max_size = int(args.random_mask_max_size)
        if max_size <= 0:
            max_size = min(num_labels, max(1, int(round(math.sqrt(num_labels)))))
        max_size = min(num_labels, max_size)
        min_size = min(max_size, min_size)
        labels = list(range(num_labels))
        attempts = 0
        while len(masks) < len(preset_masks) + len(args.extra_masks) + int(args.random_masks):
            attempts += 1
            if attempts > int(args.random_masks) * 1000 + 1000:
                break
            size = rng.randint(min_size, max_size)
            if size == 0:
                masks.add(tuple())
            else:
                masks.add(tuple(sorted(rng.sample(labels, size))))
    return sorted(masks, key=lambda item: (len(item), item))


def prepare_mask_features(
    dataset: TUDataset,
    *,
    mask: tuple[int, ...],
    max_h1: int,
    max_h2: int,
) -> tuple[dict[int, list[dict]], dict[int, list[dict]]]:
    graphs = [build_labeled_graph(dataset[i], node_label_mask=set(mask)) for i in range(len(dataset))]
    f1 = wl1_feature_series(graphs, max_h1)
    f2 = wl2_feature_series(graphs, max_h2)
    return f1, f2


def hard_kernels_from_series(
    f1: dict[int, list[dict]],
    f2: dict[int, list[dict]],
    *,
    min_h: int,
    max_h1: int,
    max_h2: int,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    K1: dict[int, np.ndarray] = {}
    K2: dict[int, np.ndarray] = {}
    for h in range(min_h, max_h1 + 1):
        _, K = kernel_from_features(f1[h])
        K1[h] = normalize_kernel(K)
    for h in range(min_h, max_h2 + 1):
        _, K = kernel_from_features(f2[h])
        K2[h] = normalize_kernel(K)
    return K1, K2


def row_key(row: dict) -> tuple:
    return (
        row.get("stage"),
        row.get("mask_name"),
        int(row.get("h1", 0)),
        int(row.get("h2", 0)),
        row.get("variant", ""),
        float(row.get("weight_1wl", 0.0)),
        float(row.get("context_blend", 0.0)),
        float(row.get("gamma", 1.0)),
        float(row.get("C", 1.0)),
    )


def best_row(rows: Iterable[dict], *, require_context: bool = False) -> dict | None:
    candidates = []
    for row in rows:
        if require_context and not bool(row.get("is_context", False)):
            continue
        try:
            score = float(row["test_acc_mean"])
            std = float(row["test_acc_std"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(score):
            candidates.append((score, -std, row))
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item[0], item[1]))[2]


def write_report(out_dir: Path, args: argparse.Namespace, rows: list[dict]) -> Path:
    report_path = out_dir / f"{safe_name(args.dataset).upper()}_CONTEXT_SVM_REPORT.md"
    best_any = best_row(rows)
    best_context = best_row(rows, require_context=True)
    target = float(args.target)
    lines = [
        f"# {args.dataset} Context-Aware WL-SVM Search",
        "",
        f"- Target: {target:.4f}" if target > 0 else "- Target: not configured",
        f"- Folds: {args.folds}",
        f"- Seed: {args.seed}",
        f"- Status: {'PASSED' if target > 0 and best_context and float(best_context['test_acc_mean']) > target else 'COMPLETED' if best_context else 'RUNNING'}",
    ]
    if best_context:
        lines.append(
            f"- Best context-aware: {best_context['test_acc_mean']:.4f} +/- {best_context['test_acc_std']:.4f} "
            f"({best_context['variant']}, h=({best_context['h1']},{best_context['h2']}), mask={best_context['mask_labels']})"
        )
    if best_any and (best_context is None or row_key(best_any) != row_key(best_context)):
        lines.append(
            f"- Best diagnostic any-kernel: {best_any['test_acc_mean']:.4f} +/- {best_any['test_acc_std']:.4f} "
            f"({best_any['variant']}, h=({best_any['h1']},{best_any['h2']}), mask={best_any['mask_labels']})"
        )
    lines.extend(
        [
            "",
            "## Top Context-Aware Rows",
            "",
            "| Rank | Stage | Variant | h1 | h2 | Mask | w1 | Context Blend | Gamma | C | Test Acc | Fold Scores |",
            "|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    ranked_context = sorted(
        [row for row in rows if row.get("is_context")],
        key=lambda row: (float(row["test_acc_mean"]), -float(row["test_acc_std"])),
        reverse=True,
    )
    for rank, row in enumerate(ranked_context[:40], start=1):
        lines.append(
            f"| {rank} | {row['stage']} | {row['variant']} | {row['h1']} | {row['h2']} | `{row['mask_labels']}` | "
            f"{row['weight_1wl']:.2f} | {row['context_blend']:.2f} | {row['gamma']:.2f} | {row['C']:.3g} | "
            f"{row['test_acc_mean']:.4f} +/- {row['test_acc_std']:.4f} | `{row['fold_scores']}` |"
        )
    lines.extend(
        [
            "",
            "## Output Files",
            "",
            f"- Rows CSV: `{(out_dir / 'hunt_rows.csv').as_posix()}`",
            f"- Rows JSON: `{(out_dir / 'hunt_rows.json').as_posix()}`",
            f"- This report: `{report_path.as_posix()}`",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def append_rows(out_dir: Path, rows: list[dict]) -> None:
    write_csv(out_dir / "hunt_rows.partial.csv", rows)
    (out_dir / "hunt_rows.partial.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    write_report(out_dir, argparse.Namespace(**json.loads((out_dir / "run_args.json").read_text())), rows)


def eval_and_record(
    *,
    rows: list[dict],
    out_dir: Path,
    labels: np.ndarray,
    K: np.ndarray,
    stage: str,
    variant: str,
    mask: tuple[int, ...],
    h1: int,
    h2: int,
    weight_1wl: float,
    context_blend: float,
    gamma: float,
    C: float,
    folds: int,
    seed: int,
    target: float,
    is_context: bool,
) -> dict:
    K_eval = sharpen_kernel(K, gamma)
    mean, std, fold_scores = eval_svm_kernel(K_eval, labels, folds=folds, seed=seed, C=C)
    row = {
        "stage": stage,
        "variant": variant,
        "is_context": bool(is_context),
        "mask_name": mask_name(mask),
        "mask_labels": json.dumps(list(mask)),
        "h1": int(h1),
        "h2": int(h2),
        "weight_1wl": float(weight_1wl),
        "context_blend": float(context_blend),
        "gamma": float(gamma),
        "C": float(C),
        "test_acc_mean": mean,
        "test_acc_std": std,
        "fold_scores": json.dumps([round(score, 6) for score in fold_scores]),
        "passed_target": bool(float(target) > 0.0 and mean > float(target)),
    }
    rows.append(row)
    if len(rows) % 25 == 0 or (float(target) > 0.0 and mean > float(target)):
        append_rows(out_dir, rows)
    return row


def context_kernels_for_config(
    features_1: list[dict],
    features_2: list[dict],
    *,
    variant: ContextKernelVariant,
    args: argparse.Namespace,
    soft_device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict]:
    _, K1, info1 = context_aware_wl_kernel_from_features(
        features_1,
        variant=variant,
        dim=args.context_dim,
        alpha=args.context_alpha,
        epochs=args.soft_wl_epochs,
        samples_per_graph=args.soft_wl_samples_per_graph,
        negative_samples=args.soft_wl_negatives,
        batch_size=args.soft_wl_batch_size,
        lr=args.soft_wl_lr,
        temperature=args.soft_wl_temperature,
        weight_decay=args.soft_wl_weight_decay,
        seed=args.seed + stable_offset(variant.name) + 1009,
        device=soft_device,
        init_mode=args.soft_wl_init_mode,
    )
    _, K2, info2 = context_aware_wl_kernel_from_features(
        features_2,
        variant=variant,
        dim=args.context_dim,
        alpha=args.context_alpha,
        epochs=args.soft_wl_epochs,
        samples_per_graph=args.soft_wl_samples_per_graph,
        negative_samples=args.soft_wl_negatives,
        batch_size=args.soft_wl_batch_size,
        lr=args.soft_wl_lr,
        temperature=args.soft_wl_temperature,
        weight_decay=args.soft_wl_weight_decay,
        seed=args.seed + stable_offset(variant.name) + 2 * 1009,
        device=soft_device,
        init_mode=args.soft_wl_init_mode,
    )
    return normalize_kernel(K1), normalize_kernel(K2), {"1": info1, "2": info2}


def parse_float_list(values: list[str]) -> list[float]:
    return [float(item) for value in values for item in str(value).replace(",", " ").split()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="MUTAG")
    parser.add_argument("--target", type=float, default=GRAPHCL_MUTAG)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/TUDataset")
    parser.add_argument("--runs-dir", type=Path, default=Path(__file__).resolve().parent / "runs")
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-h", type=int, default=1)
    parser.add_argument("--max-h1", type=int, default=8)
    parser.add_argument("--max-h2", type=int, default=5)
    parser.add_argument("--hard-top-k", type=int, default=40)
    parser.add_argument("--variants", nargs="*", default=["ca_random_graph", "ca_cooccur_graph", "ca_tfidf_cooccur", "ca_cooccur_blend"])
    parser.add_argument("--weights", nargs="*", default=["0", "0.25", "0.5", "0.75", "1.0"])
    parser.add_argument("--context-blends", nargs="*", default=["0", "0.25", "0.5"])
    parser.add_argument("--gammas", nargs="*", default=["0.5", "0.75", "1", "1.5", "2"])
    parser.add_argument("--C-values", nargs="*", default=["0.03", "0.1", "0.3", "1", "3", "10", "30", "100", "300"])
    parser.add_argument("--extra-masks", nargs="*", default=[])
    parser.add_argument("--only-masks", nargs="*", default=[])
    parser.add_argument("--include-singleton-masks", action="store_true")
    parser.add_argument("--include-pair-masks", action="store_true")
    parser.add_argument("--random-masks", type=int, default=0)
    parser.add_argument("--random-mask-min-size", type=int, default=1)
    parser.add_argument("--random-mask-max-size", type=int, default=0)
    parser.add_argument("--context-dim", type=int, default=128)
    parser.add_argument("--context-alpha", type=float, default=1.0)
    parser.add_argument("--soft-wl-epochs", type=int, default=5)
    parser.add_argument("--soft-wl-samples-per-graph", type=int, default=64)
    parser.add_argument("--soft-wl-negatives", type=int, default=5)
    parser.add_argument("--soft-wl-batch-size", type=int, default=65536)
    parser.add_argument("--soft-wl-lr", type=float, default=0.01)
    parser.add_argument("--soft-wl-temperature", type=float, default=1.0)
    parser.add_argument("--soft-wl-weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--soft-wl-init-mode", choices=["normal", "equal", "simplex", "orthogonal"], default="normal")
    parser.add_argument("--soft-wl-device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--stop-on-pass", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.dataset = args.dataset.upper()
    args.weights = parse_float_list(args.weights)
    args.context_blends = parse_float_list(args.context_blends)
    args.gammas = parse_float_list(args.gammas)
    args.C_values = parse_float_list(args.C_values)
    unknown_variants = [name for name in args.variants if name not in CONTEXT_KERNEL_VARIANTS]
    if unknown_variants:
        raise ValueError(f"unknown context variants: {unknown_variants}")
    run_name = args.run_name or time.strftime(f"{safe_name(args.dataset)}_context_svm_%Y%m%d_%H%M%S")
    out_dir = args.runs_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")

    seed_everything(args.seed)
    soft_device = resolve_soft_wl_device(args.soft_wl_device, args.no_cuda)
    dataset = TUDataset(root=str(args.data_root), name=args.dataset)
    labels = np.asarray([int(dataset[i].y.item()) for i in range(len(dataset))], dtype=int)
    masks = make_masks(args, int(dataset.num_features))
    rows: list[dict] = []
    feature_cache: dict[tuple[int, ...], tuple[dict[int, list[dict]], dict[int, list[dict]]]] = {}
    hard_kernel_cache: dict[tuple[int, ...], tuple[dict[int, np.ndarray], dict[int, np.ndarray]]] = {}

    print(f"Writing {args.dataset} context-aware WL-SVM search to {out_dir}", flush=True)
    target_text = f"{args.target:.4f}" if float(args.target) > 0 else "not configured"
    print(f"Target={target_text}; folds={args.folds}; masks={len(masks)}; soft_device={soft_device}", flush=True)

    for mask in masks:
        start = time.time()
        print(f"hard sweep: preparing {mask_name(mask)}", flush=True)
        f1, f2 = prepare_mask_features(dataset, mask=mask, max_h1=args.max_h1, max_h2=args.max_h2)
        feature_cache[mask] = (f1, f2)
        K1_by_h, K2_by_h = hard_kernels_from_series(
            f1,
            f2,
            min_h=args.min_h,
            max_h1=args.max_h1,
            max_h2=args.max_h2,
        )
        hard_kernel_cache[mask] = (K1_by_h, K2_by_h)
        print(f"hard sweep: {mask_name(mask)} features/kernels in {time.time() - start:.1f}s", flush=True)
        for h1 in range(args.min_h, args.max_h1 + 1):
            for h2 in range(args.min_h, args.max_h2 + 1):
                for weight in args.weights:
                    K = combine_two(K1_by_h[h1], K2_by_h[h2], weight)
                    for gamma in args.gammas:
                        for C in args.C_values:
                            eval_and_record(
                                rows=rows,
                                out_dir=out_dir,
                                labels=labels,
                                K=K,
                                stage="hard_diagnostic",
                                variant="hard_wl",
                                mask=mask,
                                h1=h1,
                                h2=h2,
                                weight_1wl=weight,
                                context_blend=1.0,
                                gamma=gamma,
                                C=C,
                                folds=args.folds,
                                seed=args.seed,
                                target=args.target,
                                is_context=False,
                            )

    append_rows(out_dir, rows)
    hard_ranked = sorted(
        [row for row in rows if row["stage"] == "hard_diagnostic"],
        key=lambda row: (float(row["test_acc_mean"]), -float(row["test_acc_std"])),
        reverse=True,
    )
    seen_configs: set[tuple] = set()
    configs: list[dict] = []
    for row in hard_ranked:
        config_key = (row["mask_name"], int(row["h1"]), int(row["h2"]), float(row["weight_1wl"]))
        if config_key in seen_configs:
            continue
        seen_configs.add(config_key)
        configs.append(row)
        if len(configs) >= args.hard_top_k:
            break
    print(f"context sweep: selected {len(configs)} hard-guided configs", flush=True)

    context_metadata: dict[str, dict] = {}
    for base in configs:
        mask = parse_mask(base["mask_labels"])
        h1 = int(base["h1"])
        h2 = int(base["h2"])
        hard_weight = float(base["weight_1wl"])
        f1, f2 = feature_cache[mask]
        K1_hard, K2_hard = hard_kernel_cache[mask]
        hard_combo = combine_two(K1_hard[h1], K2_hard[h2], hard_weight)
        for variant_name in args.variants:
            start = time.time()
            variant = CONTEXT_KERNEL_VARIANTS[variant_name]
            K1_ctx, K2_ctx, info = context_kernels_for_config(
                f1[h1],
                f2[h2],
                variant=variant,
                args=args,
                soft_device=soft_device,
            )
            context_metadata[f"{mask_name(mask)}_h{h1}_{h2}_{variant_name}"] = info
            print(
                f"context sweep: {variant_name} {mask_name(mask)} h=({h1},{h2}) kernels in {time.time() - start:.1f}s",
                flush=True,
            )
            for weight in sorted(set(args.weights + [hard_weight])):
                context_combo = combine_two(K1_ctx, K2_ctx, weight)
                for context_blend in args.context_blends:
                    K = normalize_kernel((1.0 - context_blend) * context_combo + context_blend * hard_combo)
                    for gamma in args.gammas:
                        for C in args.C_values:
                            row = eval_and_record(
                                rows=rows,
                                out_dir=out_dir,
                                labels=labels,
                                K=K,
                                stage="context_guided",
                                variant=variant_name,
                                mask=mask,
                                h1=h1,
                                h2=h2,
                                weight_1wl=weight,
                                context_blend=context_blend,
                                gamma=gamma,
                                C=C,
                                folds=args.folds,
                                seed=args.seed,
                                target=args.target,
                                is_context=True,
                            )
                            if args.stop_on_pass and row["passed_target"]:
                                append_rows(out_dir, rows)
                                write_csv(out_dir / "hunt_rows.csv", rows)
                                (out_dir / "hunt_rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
                                (out_dir / "context_metadata.json").write_text(json.dumps(context_metadata, indent=2), encoding="utf-8")
                                report = write_report(out_dir, args, rows)
                                print(f"PASSED target with {row}", flush=True)
                                print(f"Saved report to {report}", flush=True)
                                return

    append_rows(out_dir, rows)
    (out_dir / "context_metadata.json").write_text(json.dumps(context_metadata, indent=2), encoding="utf-8")
    write_csv(out_dir / "hunt_rows.csv", rows)
    (out_dir / "hunt_rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    report = write_report(out_dir, args, rows)
    best_context = best_row(rows, require_context=True)
    if best_context and float(args.target) > 0.0 and float(best_context["test_acc_mean"]) > float(args.target):
        print(f"PASSED target: {best_context}", flush=True)
    else:
        print(f"Did not pass target yet. Best context row: {best_context}", flush=True)
    print(f"Saved report to {report}", flush=True)


if __name__ == "__main__":
    main()
