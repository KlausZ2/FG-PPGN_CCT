#!/usr/bin/env python3
"""Fairer context-aware WL-SVM evaluation.

This script keeps the old context-aware WL kernel construction, but changes the
model-selection protocol: each outer fold selects the SVM/kernel hyperparameters
on its validation split, then evaluates the selected configuration once on the
held-out test split.

The kernel construction is still transductive in the unsupervised sense because
WL color dictionaries, IDF-style quantities, and co-occurrence embeddings are
built once on the dataset graph structures. The report states this explicitly.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from torch_geometric.datasets import TUDataset


ROOT = Path(__file__).resolve().parents[1]
CONTEXT_DIR = ROOT / "context_aware_wl"
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(CONTEXT_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

from hunt_mutag_graphcl import combine_two, normalize_kernel, sharpen_kernel  # noqa: E402
from run_context_aware_small3 import (  # noqa: E402
    CONTEXT_KERNEL_VARIANTS,
    context_aware_wl_kernel_from_features,
    safe_name,
    stable_offset,
    write_csv,
)
from run_recent_gnn_datasets import kernel_from_features  # noqa: E402
from run_soft_wl_h_sweep import wl1_feature_series, wl2_feature_series  # noqa: E402
from train_gin_gine_wl_node_labels import (  # noqa: E402
    build_labeled_graph,
    resolve_soft_wl_device,
    seed_everything,
    stratified_kfold,
)


DATASETS = ["MUTAG", "PTC_MR", "ENZYMES", "IMDB-BINARY", "BZR", "COX2", "DHFR"]

DEFAULT_H_PAIRS: dict[str, list[tuple[int, int]]] = {
    "MUTAG": [(1, 1), (2, 1), (3, 1), (3, 2), (4, 1)],
    "PTC_MR": [(1, 1), (2, 1), (3, 1), (4, 2), (6, 3)],
    "ENZYMES": [(1, 1), (2, 1), (3, 1), (4, 2)],
    "IMDB-BINARY": [(1, 1), (2, 1), (2, 2), (3, 1)],
    "BZR": [(1, 1), (2, 1), (3, 1), (4, 2), (4, 3), (6, 3)],
    "COX2": [(1, 1), (2, 1), (3, 1), (3, 2), (4, 2)],
    "DHFR": [(1, 1), (2, 1), (3, 1), (4, 2), (7, 1)],
}

DEFAULT_MASKS: dict[str, list[tuple[int, ...]]] = {
    "MUTAG": [tuple(), (0, 2, 3)],
    "PTC_MR": [tuple(), (1, 2, 6, 16), (1, 2, 4, 5, 6, 10, 11, 12, 14)],
    "ENZYMES": [tuple()],
    "IMDB-BINARY": [tuple()],
    "BZR": [tuple(), (7, 10, 32, 50), (23,)],
    "COX2": [tuple()],
    "DHFR": [tuple(), (12, 13, 16, 28, 41, 47, 52), (3, 8, 9, 14, 21, 29, 32, 39, 42, 47)],
}

OLD_ORACLE_CONTEXT = {
    "MUTAG": ("0.9094 +/- 0.0223", 0.9094, 0.0223),
    "PTC_MR": ("0.7064 +/- 0.0344", 0.7064, 0.0344),
    "ENZYMES": ("0.5983 +/- 0.0266", 0.5983, 0.0266),
    "IMDB-BINARY": ("0.7470 +/- 0.0075", 0.7470, 0.0075),
    "BZR": ("0.9012 +/- 0.0078", 0.9012, 0.0078),
    "COX2": ("0.8501 +/- 0.0150", 0.8501, 0.0150),
    "DHFR": ("0.8598 +/- 0.0283", 0.8598, 0.0283),
}

BEST_NON_CONTEXT = {
    "MUTAG": "GraphCL 0.8936",
    "PTC_MR": "SimGRACE 0.6248",
    "ENZYMES": "GIN+soft WLCL 0.3267 +/- 0.0335",
    "IMDB-BINARY": "GIN+soft WLCL 0.7510 +/- 0.0275",
    "BZR": "DGK+SVM 0.8495 +/- 0.0257",
    "COX2": "GIN+soft WLCL 0.8009 +/- 0.0192",
    "DHFR": "DGK+SVM 0.8148 +/- 0.0321",
}


@dataclass(frozen=True)
class CandidateSpec:
    dataset: str
    mask: tuple[int, ...]
    h1: int
    h2: int
    variant: str
    weight_1wl: float
    context_blend: float
    gamma: float
    C: float


@dataclass
class FoldBest:
    val_acc: float = -1.0
    val_margin: float = -1.0
    spec: CandidateSpec | None = None
    K_eval: np.ndarray | None = None


def mask_name(mask: tuple[int, ...]) -> str:
    return "none" if not mask else "mask_" + "_".join(str(item) for item in mask)


def format_mask(mask: tuple[int, ...]) -> str:
    return "[" + ",".join(str(item) for item in mask) + "]"


def parse_float_list(values: Iterable[str]) -> list[float]:
    return [float(item) for value in values for item in str(value).replace(",", " ").split()]


def parse_h_pairs(values: Iterable[str]) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for value in values:
        for item in str(value).replace(";", " ").split():
            left, right = item.replace("x", ",").split(",", maxsplit=1)
            pairs.append((int(left), int(right)))
    return pairs


def eval_precomputed(K: np.ndarray, labels: np.ndarray, train_idx: list[int], eval_idx: list[int], C: float) -> tuple[float, np.ndarray]:
    model = SVC(kernel="precomputed", C=float(C), cache_size=512)
    model.fit(K[np.ix_(train_idx, train_idx)], labels[train_idx])
    pred = model.predict(K[np.ix_(eval_idx, train_idx)])
    return float(accuracy_score(labels[eval_idx], pred)), pred


def validation_margin(K: np.ndarray, labels: np.ndarray, train_idx: list[int], val_idx: list[int], C: float) -> float:
    model = SVC(kernel="precomputed", C=float(C), cache_size=512)
    model.fit(K[np.ix_(train_idx, train_idx)], labels[train_idx])
    if not hasattr(model, "decision_function"):
        return 0.0
    values = model.decision_function(K[np.ix_(val_idx, train_idx)])
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        return float(np.mean(np.abs(values)))
    order = np.sort(values, axis=1)
    return float(np.mean(order[:, -1] - order[:, -2]))


def update_fold_bests(
    *,
    fold_bests: list[FoldBest],
    splits: list[tuple[list[int], list[int], list[int]]],
    labels: np.ndarray,
    K_eval: np.ndarray,
    spec_base: dict,
    C_values: list[float],
) -> None:
    for C in C_values:
        spec = CandidateSpec(C=float(C), **spec_base)
        for fold_idx, (train_idx, val_idx, _test_idx) in enumerate(splits):
            val_acc, _ = eval_precomputed(K_eval, labels, train_idx, val_idx, C)
            margin = validation_margin(K_eval, labels, train_idx, val_idx, C)
            current = fold_bests[fold_idx]
            better = val_acc > current.val_acc + 1.0e-12
            tied = abs(val_acc - current.val_acc) <= 1.0e-12
            if tied and (margin > current.val_margin + 1.0e-12):
                better = True
            if tied and abs(margin - current.val_margin) <= 1.0e-12 and current.spec is not None:
                better = (float(C), spec.variant, spec.h1, spec.h2) < (
                    float(current.spec.C),
                    current.spec.variant,
                    current.spec.h1,
                    current.spec.h2,
                )
            if better:
                current.val_acc = val_acc
                current.val_margin = margin
                current.spec = spec
                current.K_eval = K_eval.copy()


def context_kernels(
    features_1: list[dict],
    features_2: list[dict],
    *,
    variant_name: str,
    args: argparse.Namespace,
    soft_device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    variant = CONTEXT_KERNEL_VARIANTS[variant_name]
    _, K1, _ = context_aware_wl_kernel_from_features(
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
        seed=args.seed + stable_offset(variant_name) + 1009,
        device=soft_device,
        init_mode=args.soft_wl_init_mode,
    )
    _, K2, _ = context_aware_wl_kernel_from_features(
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
        seed=args.seed + stable_offset(variant_name) + 2 * 1009,
        device=soft_device,
        init_mode=args.soft_wl_init_mode,
    )
    return normalize_kernel(K1), normalize_kernel(K2)


def evaluate_dataset(dataset_name: str, args: argparse.Namespace, out_dir: Path, soft_device: torch.device) -> tuple[dict, list[dict]]:
    start = time.time()
    dataset = TUDataset(root=str(args.data_root), name=dataset_name)
    labels = np.asarray([int(dataset[i].y.item()) for i in range(len(dataset))], dtype=int)
    splits = stratified_kfold(labels, args.folds, seed=args.seed, protocol="nested")
    masks = DEFAULT_MASKS[dataset_name]
    h_pairs = parse_h_pairs(args.h_pairs) if args.h_pairs else DEFAULT_H_PAIRS[dataset_name]
    max_h1 = max(h1 for h1, _ in h_pairs)
    max_h2 = max(h2 for _, h2 in h_pairs)
    fold_bests = [FoldBest() for _ in splits]
    rows: list[dict] = []

    print(
        f"{dataset_name}: {len(labels)} graphs, masks={len(masks)}, h_pairs={len(h_pairs)}, variants={len(args.variants)}",
        flush=True,
    )
    dataset_dir = out_dir / safe_name(dataset_name)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    candidate_count = 0
    for mask in masks:
        mask_start = time.time()
        graphs = [build_labeled_graph(dataset[i], node_label_mask=set(mask)) for i in range(len(dataset))]
        f1_series = wl1_feature_series(graphs, max_h1)
        f2_series = wl2_feature_series(graphs, max_h2)
        hard_1 = {h: normalize_kernel(kernel_from_features(f1_series[h])[1]) for h in sorted({h1 for h1, _ in h_pairs})}
        hard_2 = {h: normalize_kernel(kernel_from_features(f2_series[h])[1]) for h in sorted({h2 for _, h2 in h_pairs})}
        print(f"{dataset_name}: mask={format_mask(mask)} WL features ready in {time.time() - mask_start:.1f}s", flush=True)

        for h1, h2 in h_pairs:
            hard_combo_cache = {
                weight: combine_two(hard_1[h1], hard_2[h2], float(weight))
                for weight in sorted(set(float(item) for item in args.weights))
            }
            for variant_name in args.variants:
                kernel_start = time.time()
                K1_ctx, K2_ctx = context_kernels(
                    f1_series[h1],
                    f2_series[h2],
                    variant_name=variant_name,
                    args=args,
                    soft_device=soft_device,
                )
                print(
                    f"{dataset_name}: {variant_name} mask={format_mask(mask)} h=({h1},{h2}) kernels "
                    f"in {time.time() - kernel_start:.1f}s",
                    flush=True,
                )
                for weight in args.weights:
                    weight = float(weight)
                    context_combo = combine_two(K1_ctx, K2_ctx, weight)
                    hard_combo = hard_combo_cache[weight]
                    for context_blend in args.context_blends:
                        context_blend = float(context_blend)
                        K_base = normalize_kernel((1.0 - context_blend) * context_combo + context_blend * hard_combo)
                        for gamma in args.gammas:
                            gamma = float(gamma)
                            candidate_count += len(args.C_values)
                            K_eval = sharpen_kernel(K_base, gamma)
                            spec_base = {
                                "dataset": dataset_name,
                                "mask": mask,
                                "h1": int(h1),
                                "h2": int(h2),
                                "variant": variant_name,
                                "weight_1wl": weight,
                                "context_blend": context_blend,
                                "gamma": gamma,
                            }
                            update_fold_bests(
                                fold_bests=fold_bests,
                                splits=splits,
                                labels=labels,
                                K_eval=K_eval,
                                spec_base=spec_base,
                                C_values=args.C_values,
                            )

    for fold_idx, ((train_idx, val_idx, test_idx), best) in enumerate(zip(splits, fold_bests)):
        if best.spec is None or best.K_eval is None:
            raise RuntimeError(f"{dataset_name}: no selected candidate for fold {fold_idx}")
        train_val = sorted(set(train_idx) | set(val_idx))
        test_acc, pred = eval_precomputed(best.K_eval, labels, train_val, test_idx, best.spec.C)
        row = {
            "dataset": dataset_name,
            "fold": fold_idx,
            "val_acc": float(best.val_acc),
            "test_acc": float(test_acc),
            "test_size": int(len(test_idx)),
            "candidate_count": int(candidate_count),
            "variant": best.spec.variant,
            "h1": int(best.spec.h1),
            "h2": int(best.spec.h2),
            "mask": format_mask(best.spec.mask),
            "weight_1wl": float(best.spec.weight_1wl),
            "context_blend": float(best.spec.context_blend),
            "gamma": float(best.spec.gamma),
            "C": float(best.spec.C),
            "test_labels": json.dumps([int(labels[i]) for i in test_idx]),
            "test_pred": json.dumps([int(x) for x in pred.tolist()]),
        }
        rows.append(row)

    summary = {
        "dataset": dataset_name,
        "graphs": int(len(labels)),
        "classes": int(len(np.unique(labels))),
        "folds": int(args.folds),
        "seed": int(args.seed),
        "candidate_count": int(candidate_count),
        "test_acc_mean": float(np.mean([row["test_acc"] for row in rows])),
        "test_acc_std": float(np.std([row["test_acc"] for row in rows])),
        "val_acc_mean": float(np.mean([row["val_acc"] for row in rows])),
        "val_acc_std": float(np.std([row["val_acc"] for row in rows])),
        "seconds": float(time.time() - start),
        "h_pairs": json.dumps([[int(a), int(b)] for a, b in h_pairs]),
        "masks": json.dumps([list(mask) for mask in masks]),
    }
    write_csv(dataset_dir / "fair_context_wl_svm_rows.csv", rows)
    write_csv(dataset_dir / "fair_context_wl_svm_summary.csv", [summary])
    (dataset_dir / "fair_context_wl_svm_rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (dataset_dir / "fair_context_wl_svm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"{dataset_name}: fair test={summary['test_acc_mean']:.4f} +/- {summary['test_acc_std']:.4f} "
        f"({candidate_count} candidates)",
        flush=True,
    )
    return summary, rows


def parse_mean_std(text: str) -> tuple[float, float]:
    if "+/-" in text:
        left, right = text.split("+/-", maxsplit=1)
        return float(left.strip()), float(right.strip().split()[0])
    return float(text.strip()), math.nan


def load_previous_wlcl() -> dict[str, str]:
    path = ROOT / "results/gin_gine_wl/BEST_OUR_MODEL_HYPERPARAMETERS.md"
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| ") or line.startswith("| Dataset") or line.startswith("|---"):
            continue
        parts = [part.strip() for part in line.strip("|").split("|")]
        if len(parts) < 8:
            continue
        dataset, encoder, variant, _seed, _h, _mask, acc, std = parts[:8]
        try:
            out[dataset] = f"{encoder}+{variant} WLCL {float(acc):.4f} +/- {float(std):.4f}"
        except ValueError:
            continue
    return out


def load_classic_best() -> dict[str, str]:
    path = ROOT / "results/benchmarks/classic_gnn_models_7datasets_5fold_50ep/BENCHMARK_COMPARISON.md"
    best: dict[str, tuple[float, str]] = {}
    if not path.exists():
        return {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| ") or line.startswith("| Dataset") or line.startswith("|---"):
            continue
        parts = [part.strip() for part in line.strip("|").split("|")]
        if len(parts) < 3:
            continue
        dataset, model, test = parts[:3]
        try:
            mean, std = parse_mean_std(test)
        except ValueError:
            continue
        label = f"{model} {mean:.4f} +/- {std:.4f}"
        if dataset not in best or mean > best[dataset][0]:
            best[dataset] = (mean, label)
    return {dataset: label for dataset, (_mean, label) in best.items()}


def load_context_gnn_selected() -> dict[str, str]:
    path = CONTEXT_DIR / "negative_augmentation_best.csv"
    out: dict[str, str] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            dataset = row["dataset"]
            group = row.get("selected_after_sweep_group", "")
            model = row.get("selected_after_sweep_model", "")
            fusion = row.get("selected_after_sweep_fusion", "")
            mean = float(row["selected_after_sweep_mean"])
            std = float(row["selected_after_sweep_std"])
            prefix = "context-GNN" if group == "previous_context_gnn" else f"context-GNN/{group}"
            out[dataset] = f"{prefix} {model}/{fusion} {mean:.4f} +/- {std:.4f}"
    return out


def write_report(out_dir: Path, args: argparse.Namespace, summaries: list[dict], rows: list[dict]) -> Path:
    previous_wlcl = load_previous_wlcl()
    classic_best = load_classic_best()
    context_gnn = load_context_gnn_selected()
    report_path = out_dir / "FAIR_CONTEXT_WL_SVM_REPORT.md"

    lines = [
        "# Fair Context-Aware WL-SVM Report",
        "",
        "## Protocol",
        "",
        f"- Datasets: {', '.join(summary['dataset'] for summary in summaries)}",
        f"- Outer evaluation: {args.folds}-fold train/val/test split, seed `{args.seed}`.",
        "- Selection rule: for each outer fold, choose context/WL/SVM hyperparameters by validation accuracy only; test accuracy is computed once after selection.",
        "- Kernel construction: transductive unsupervised construction over graph structures is still used. Test labels are not used for SVM fitting or hyperparameter selection.",
        f"- Variants: `{', '.join(args.variants)}`",
        f"- Weights: `{', '.join(str(x) for x in args.weights)}`; context blends: `{', '.join(str(x) for x in args.context_blends)}`; gammas: `{', '.join(str(x) for x in args.gammas)}`; C: `{', '.join(str(x) for x in args.C_values)}`",
        "",
        "## Main Comparison",
        "",
        "| Dataset | Fair Context WL-SVM | Old Search-Best Context WL-SVM | Context-GNN/NegAug | Best Non-Context | Previous WLCL | Classic GNN Best |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    summary_by_dataset = {row["dataset"]: row for row in summaries}
    for dataset in DATASETS:
        if dataset not in summary_by_dataset:
            continue
        summary = summary_by_dataset[dataset]
        fair = f"{summary['test_acc_mean']:.4f} +/- {summary['test_acc_std']:.4f}"
        old = OLD_ORACLE_CONTEXT.get(dataset, ("n/a", math.nan, math.nan))[0]
        lines.append(
            f"| {dataset} | **{fair}** | {old} | "
            f"{context_gnn.get(dataset, 'n/a')} | {BEST_NON_CONTEXT.get(dataset, 'n/a')} | "
            f"{previous_wlcl.get(dataset, 'n/a')} | {classic_best.get(dataset, 'n/a')} |"
        )

    lines.extend(
        [
            "",
            "## Per-Dataset Search Space",
            "",
            "| Dataset | Candidate Count/Fold | h pairs | Masks |",
            "|---|---:|---|---|",
        ]
    )
    for dataset in DATASETS:
        if dataset not in summary_by_dataset:
            continue
        summary = summary_by_dataset[dataset]
        h_pairs = json.loads(summary["h_pairs"])
        masks = json.loads(summary["masks"])
        h_text = ", ".join(f"({a},{b})" for a, b in h_pairs)
        mask_text = ", ".join("[" + ",".join(str(x) for x in mask) + "]" for mask in masks)
        lines.append(f"| {dataset} | {summary['candidate_count']} | `{h_text}` | `{mask_text}` |")

    lines.extend(
        [
            "",
            "## Selected Fold Configs",
            "",
            "| Dataset | Fold | Val Acc | Test Acc | Variant | h1 | h2 | Mask | w1 | Blend | Gamma | C |",
            "|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['fold']} | {row['val_acc']:.4f} | {row['test_acc']:.4f} | "
            f"`{row['variant']}` | {row['h1']} | {row['h2']} | `{row['mask']}` | "
            f"{row['weight_1wl']:.2f} | {row['context_blend']:.2f} | {row['gamma']:.2f} | {row['C']:.3g} |"
        )

    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- Summary CSV: `{(out_dir / 'fair_context_wl_svm_summary.csv').as_posix()}`",
            f"- Fold rows CSV: `{(out_dir / 'fair_context_wl_svm_rows.csv').as_posix()}`",
            f"- Run args: `{(out_dir / 'run_args.json').as_posix()}`",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/TUDataset")
    parser.add_argument("--runs-dir", type=Path, default=CONTEXT_DIR / "runs")
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--variants", nargs="*", default=list(CONTEXT_KERNEL_VARIANTS))
    parser.add_argument("--weights", nargs="*", default=["0", "0.5", "1"])
    parser.add_argument("--context-blends", nargs="*", default=["0", "0.5"])
    parser.add_argument("--gammas", nargs="*", default=["1", "2"])
    parser.add_argument("--C-values", nargs="*", default=["1", "10", "100"])
    parser.add_argument("--h-pairs", nargs="*", default=[])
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.datasets = [name.upper() for name in args.datasets]
    unknown_datasets = [name for name in args.datasets if name not in DATASETS]
    if unknown_datasets:
        raise ValueError(f"unknown dataset(s): {unknown_datasets}; known={DATASETS}")
    unknown_variants = [name for name in args.variants if name not in CONTEXT_KERNEL_VARIANTS]
    if unknown_variants:
        raise ValueError(f"unknown context variant(s): {unknown_variants}")
    args.weights = parse_float_list(args.weights)
    args.context_blends = parse_float_list(args.context_blends)
    args.gammas = parse_float_list(args.gammas)
    args.C_values = parse_float_list(args.C_values)
    if args.h_pairs:
        parse_h_pairs(args.h_pairs)

    run_name = args.run_name or time.strftime("fair_context_wl_svm_%Y%m%d_%H%M%S")
    out_dir = args.runs_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    seed_everything(args.seed)
    soft_device = resolve_soft_wl_device(args.soft_wl_device, args.no_cuda)
    print(f"Writing fair context WL-SVM run to {out_dir}; soft_device={soft_device}", flush=True)

    summaries: list[dict] = []
    all_rows: list[dict] = []
    failures: list[dict] = []
    for dataset_name in args.datasets:
        try:
            summary, rows = evaluate_dataset(dataset_name, args, out_dir, soft_device)
        except Exception as exc:
            failures.append({"dataset": dataset_name, "message": str(exc)})
            print(f"{dataset_name}: FAILED: {exc}", flush=True)
            continue
        summaries.append(summary)
        all_rows.extend(rows)
        write_csv(out_dir / "fair_context_wl_svm_summary.partial.csv", summaries)
        write_csv(out_dir / "fair_context_wl_svm_rows.partial.csv", all_rows)

    if not summaries:
        raise RuntimeError(f"no successful datasets; failures={failures}")
    write_csv(out_dir / "fair_context_wl_svm_summary.csv", summaries)
    write_csv(out_dir / "fair_context_wl_svm_rows.csv", all_rows)
    (out_dir / "fair_context_wl_svm_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    (out_dir / "fair_context_wl_svm_rows.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    if failures:
        (out_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    report = write_report(out_dir, args, summaries, all_rows)
    print(f"Saved fair context WL-SVM report to {report}", flush=True)
    if failures:
        print(f"Failures: {failures}", flush=True)


if __name__ == "__main__":
    main()
