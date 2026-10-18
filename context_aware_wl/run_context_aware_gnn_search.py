#!/usr/bin/env python3
"""Search GNN backbones combined with context-aware WL guidance.

The earlier context-aware runs showed strong precomputed-kernel SVM results.
This runner keeps the context-aware WL idea, but uses it only as graph-pair
guidance for a trainable GNN classifier backbone.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch_geometric.datasets import TUDataset


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
CONTEXT_DIR = ROOT / "context_aware_wl"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(CONTEXT_DIR))

from run_context_aware_small3 import (  # noqa: E402
    CONTEXT_KERNEL_VARIANTS,
    PAIRWISE_COLOR_KERNELS,
    ContextKernelVariant,
    context_aware_wl_kernel_from_features,
    safe_name,
    stable_offset,
    write_csv,
)
from train_gin_gine_wl_node_labels import (  # noqa: E402
    analyze_kernel,
    build_labeled_graph,
    compute_class_scalers,
    compute_hard_threshold,
    covariance_matrix,
    graph_size,
    index_wl_feature_counts,
    label_distribution,
    pair_feature_bundle,
    plot_wl_covariances,
    preprocess_data_list,
    resolve_soft_wl_device,
    seed_everything,
    structural_stats,
    train_variant,
    wl1_features,
    wl2_features,
)


DEFAULT_DATASETS = [
    "MUTAG",
    "PTC_MR",
    "ENZYMES",
    "IMDB-BINARY",
    "COX2",
    "PROTEINS",
    "NCI1",
]
ALL_MODELS = ["gin", "gine", "dgcnn", "gcn", "graphsage", "gat", "pna"]
MODEL_HINTS = {
    "MUTAG": ["dgcnn", "gin", "pna", "gine"],
    "PTC_MR": ["pna", "gin", "dgcnn", "gine"],
    "ENZYMES": ["dgcnn", "gin", "gcn", "graphsage"],
    "IMDB-BINARY": ["gin", "gcn", "dgcnn", "gat"],
    "BZR": ["gin", "gcn", "pna", "dgcnn"],
    "COX2": ["gcn", "pna", "gat", "gin"],
    "DHFR": ["dgcnn", "gin", "gcn", "pna"],
    "PROTEINS": ["gin", "dgcnn", "gcn", "pna"],
    "DD": ["dgcnn", "gin", "gcn", "pna"],
    "NCI1": ["gin", "gcn", "pna", "dgcnn"],
}
DEFAULT_FUSIONS = ["ca_sep", "ca_sep_sharp", "ca_fused", "ca_learned"]
EXPERIMENTAL_FUSIONS = ["ca_fused_learned", "hard_sep"]
PER_DATASET_NEGATIVE_KEYS = {
    "contrastive_weight",
    "contrastive_tau",
    "hard_logit_boost",
    "hard_margin",
    "hard_margin_weight",
    "projected_negative_weight",
    "hard_negative_noise_weight",
    "negative_noise_std",
    "negative_noise_max_ratio",
    "ambiguous_negative_suppression",
    "negative_anchor_budget",
    "semantic_negative_mix",
    "semantic_negative_temperature",
    "semantic_logit_margin",
    "semantic_negative_std_scale",
    "semantic_negative_min_gap",
    "semantic_bridge_alpha",
    "semantic_positive_quantile",
    "semantic_negative_k",
    "semantic_negative_bandwidth",
    "semantic_negative_max_overshoot",
    "disagreement_weight",
    "disagreement_candidates",
    "disagreement_min_strength",
    "disagreement_max_strength",
    "disagreement_metric_tau",
    "node_add_hard_negative_weight",
    "cross_class_node_add_hard_negative_weight",
    "cross_class_node_add_min_target_wl_similarity",
    "cross_class_node_add_min_wl_advantage",
    "node_add_candidates",
    "node_add_edge_ratio",
    "node_add_class_label_bias",
    "node_add_informative_threshold",
    "node_add_wl_iterations",
    "node_add_wl2_iterations",
    "node_add_max_wl_candidates_per_anchor",
    "node_add_max_wl_anchors_per_batch",
    "node_add_min_embedding_similarity",
    "node_add_min_wl_dissimilarity",
    "node_add_negative_margin",
    "node_add_temperature",
}


@dataclass(frozen=True)
class CandidateConfig:
    dataset: str
    variant: str
    h1: int
    h2: int
    mask: tuple[int, ...]
    weight_1wl: float
    hard_blend: float
    gamma: float
    svm_acc: float
    svm_std: float
    source: str


@dataclass(frozen=True)
class BestGNNConfig:
    dataset: str
    best_model: str
    fusion: str
    hidden_dim: int
    num_layers: int
    dropout: float
    sortpool_k: int
    context_variant: str
    config_rank: int
    h1: int
    h2: int
    mask: tuple[int, ...]
    weight_1wl: float
    hard_blend: float
    gamma: float
    source: str
    wl2_pair_mode: str = "ordered"


FALLBACK_CONFIGS = {
    "MUTAG": CandidateConfig("MUTAG", "ca_random_graph", 3, 1, (0, 2, 3), 0.00, 0.50, 2.00, 0.9094, 0.0223, "COMPLETED_PERFORMANCE_COMPARISON.md"),
    "PTC_MR": CandidateConfig("PTC_MR", "ca_random_graph", 6, 3, (1, 2, 6, 16), 0.50, 0.50, 0.50, 0.7064, 0.0344, "COMPLETED_PERFORMANCE_COMPARISON.md"),
    "ENZYMES": CandidateConfig("ENZYMES", "ca_cooccur_graph", 3, 1, tuple(), 0.00, 0.50, 2.00, 0.5983, 0.0266, "COMPLETED_PERFORMANCE_COMPARISON.md"),
    "IMDB-BINARY": CandidateConfig("IMDB-BINARY", "ca_cooccur_graph", 2, 1, tuple(), 1.00, 0.50, 2.00, 0.7470, 0.0075, "COMPLETED_PERFORMANCE_COMPARISON.md"),
    "BZR": CandidateConfig("BZR", "ca_random_graph", 4, 3, tuple(), 0.25, 0.25, 2.00, 0.9012, 0.0078, "COMPLETED_PERFORMANCE_COMPARISON.md"),
    "COX2": CandidateConfig("COX2", "ca_cooccur_graph", 3, 1, tuple(), 1.00, 0.25, 1.00, 0.8501, 0.0150, "COMPLETED_PERFORMANCE_COMPARISON.md"),
    "DHFR": CandidateConfig("DHFR", "ca_cooccur_graph", 7, 1, (12, 13, 16, 28, 41, 47, 52), 0.25, 0.50, 0.50, 0.8598, 0.0283, "COMPLETED_PERFORMANCE_COMPARISON.md"),
    "PROTEINS": CandidateConfig("PROTEINS", "ca_cooccur_graph", 3, 1, tuple(), 0.50, 0.50, 1.00, float("nan"), float("nan"), "pre-registered generic biochemical fallback"),
    "DD": CandidateConfig("DD", "ca_cooccur_graph", 3, 1, tuple(), 0.50, 0.50, 1.00, float("nan"), float("nan"), "pre-registered generic biochemical fallback"),
    "NCI1": CandidateConfig("NCI1", "ca_cooccur_graph", 3, 1, tuple(), 0.50, 0.50, 1.00, float("nan"), float("nan"), "pre-registered generic molecular fallback"),
}


def read_best_gnn_configs(path: Path) -> dict[str, BestGNNConfig]:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"best context-GNN config CSV not found: {path}")
    configs: dict[str, BestGNNConfig] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            dataset = str(row.get("dataset", "")).strip().upper()
            if not dataset:
                continue
            fallback = FALLBACK_CONFIGS.get(dataset)
            pair_mode = str(row.get("wl2_pair_mode") or "ordered").strip().lower()
            if pair_mode not in {"ordered", "unordered"}:
                raise ValueError(f"invalid wl2_pair_mode for {dataset} in {path}: {pair_mode}")
            configs[dataset] = BestGNNConfig(
                dataset=dataset,
                best_model=str(row.get("best_model", row.get("model", ""))).strip().lower(),
                fusion=str(row.get("fusion", "")).strip().lower(),
                hidden_dim=int(float(row.get("hidden_dim", 64))),
                num_layers=int(float(row.get("num_layers", 3))),
                dropout=float(row.get("dropout", 0.5)),
                sortpool_k=int(float(row.get("sortpool_k", 30) or 30)),
                context_variant=str(row.get("context_variant", row.get("variant", ""))).strip(),
                config_rank=int(float(row.get("config_rank", 1))),
                h1=int(float(row.get("h1", 1))),
                h2=int(float(row.get("h2", 1))),
                mask=parse_mask(row.get("mask", "[]")),
                weight_1wl=float(row.get("weight_1wl", fallback.weight_1wl if fallback else 0.5)),
                hard_blend=float(row.get("hard_blend", fallback.hard_blend if fallback else 0.5)),
                gamma=float(row.get("gamma", fallback.gamma if fallback else 1.0)),
                source=str(path),
                wl2_pair_mode=pair_mode,
            )
    return configs


def best_gnn_config_for_dataset(args: argparse.Namespace, dataset_name: str) -> BestGNNConfig | None:
    if not getattr(args, "use_best_gnn_configs", False):
        return None
    configs = read_best_gnn_configs(args.best_gnn_config_csv)
    key = dataset_name.upper()
    if key not in configs:
        raise RuntimeError(f"no best context-GNN config for {dataset_name} in {args.best_gnn_config_csv}")
    return configs[key]


def specialize_args_for_dataset(args: argparse.Namespace, dataset_name: str) -> argparse.Namespace:
    local_args = copy.copy(args)
    best = best_gnn_config_for_dataset(args, dataset_name)
    if best is not None:
        local_args.models = [best.best_model]
        local_args.fusions = [best.fusion]
        local_args.hidden_dim = int(best.hidden_dim)
        local_args.num_layers = int(best.num_layers)
        local_args.dropout = float(best.dropout)
        local_args.sortpool_k = int(best.sortpool_k)
        local_args.top_configs_per_dataset = max(int(args.top_configs_per_dataset), int(best.config_rank), 1)

    if getattr(args, "wl2_pair_mode", "auto") == "auto":
        local_args.wl2_pair_mode = best.wl2_pair_mode if best is not None else "ordered"

    config_path = getattr(args, "per_dataset_negative_config", None)
    if config_path:
        config_path = Path(config_path).expanduser().resolve()
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        overrides = payload.get(dataset_name.upper(), {})
        if not isinstance(overrides, dict):
            raise TypeError(f"per-dataset negative config for {dataset_name} must be an object")
        unknown = sorted(set(overrides) - PER_DATASET_NEGATIVE_KEYS)
        if unknown:
            raise ValueError(f"unsupported per-dataset negative keys for {dataset_name}: {unknown}")
        for key, value in overrides.items():
            setattr(local_args, key, value)
    return local_args


def select_candidate_configs(dataset_name: str, args: argparse.Namespace) -> list[CandidateConfig]:
    best = best_gnn_config_for_dataset(args, dataset_name)
    if best is None:
        return read_svm_candidates(dataset_name, args.svm_runs_dir, args.top_configs_per_dataset)
    if best.context_variant not in CONTEXT_KERNEL_VARIANTS:
        raise ValueError(
            f"unknown context variant in {best.source}: {best.context_variant}; "
            f"available={sorted(CONTEXT_KERNEL_VARIANTS)}"
        )
    # A current-model config is self-contained: it must not depend on archived
    # experiment rows merely to reconstruct the WL candidate used by the model.
    return [
        CandidateConfig(
            dataset=dataset_name,
            variant=best.context_variant,
            h1=best.h1,
            h2=best.h2,
            mask=best.mask,
            weight_1wl=best.weight_1wl,
            hard_blend=best.hard_blend,
            gamma=best.gamma,
            svm_acc=float("nan"),
            svm_std=float("nan"),
            source=best.source,
        )
    ]


def parse_mask(text: str) -> tuple[int, ...]:
    text = str(text).strip()
    if text in {"", "none", "[]"}:
        return tuple()
    text = text.replace("[", "").replace("]", "").replace(",", " ")
    return tuple(sorted(int(part) for part in text.split()))


def mask_name(mask: tuple[int, ...]) -> str:
    return "none" if not mask else "mask_" + "_".join(str(item) for item in mask)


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
        out = np.asarray(K, dtype=np.float32).copy()
    else:
        out = np.clip(K, 0.0, 1.0).astype(np.float64) ** float(gamma)
        out = out.astype(np.float32)
    np.fill_diagonal(out, 1.0)
    return out


def combine_two(K1: np.ndarray, K2: np.ndarray, weight_1wl: float) -> np.ndarray:
    w = float(weight_1wl)
    return normalize_kernel(w * K1 + (1.0 - w) * K2)


def hard_kernel_from_features_fast(features: list[dict[tuple[int, int], int]]) -> np.ndarray:
    graph_ids, graph_weights, total_counts, _ = index_wl_feature_counts(features)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    values: list[np.ndarray] = []
    for graph_idx, (ids, weights) in enumerate(zip(graph_ids, graph_weights)):
        if ids.size == 0:
            continue
        rows.append(np.full(ids.shape, graph_idx, dtype=np.int64))
        cols.append(ids.astype(np.int64))
        values.append(weights.astype(np.float32))
    if not rows:
        return np.eye(len(features), dtype=np.float32)
    X = csr_matrix(
        (
            np.concatenate(values),
            (np.concatenate(rows), np.concatenate(cols)),
        ),
        shape=(len(features), int(total_counts.shape[0])),
        dtype=np.float32,
    )
    raw = (X @ X.T).toarray().astype(np.float32)
    return normalize_kernel(raw)


def dataset_matches_path(dataset: str, path: Path) -> bool:
    return safe_name(dataset) in path.as_posix().lower()


def read_svm_candidates(dataset: str, runs_dir: Path, top_k: int) -> list[CandidateConfig]:
    rows: list[CandidateConfig] = []
    runs_dir = runs_dir.expanduser().resolve()
    for csv_path in sorted(runs_dir.glob("**/hunt_rows.csv")):
        if not dataset_matches_path(dataset, csv_path):
            continue
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    if str(row.get("is_context", "")).lower() != "true":
                        continue
                    variant = str(row.get("variant", ""))
                    if variant not in CONTEXT_KERNEL_VARIANTS:
                        continue
                    try:
                        try:
                            source = str(csv_path.resolve().relative_to(ROOT))
                        except ValueError:
                            source = str(csv_path)
                        rows.append(
                            CandidateConfig(
                                dataset=dataset,
                                variant=variant,
                                h1=int(float(row.get("h1", 1))),
                                h2=int(float(row.get("h2", 1))),
                                mask=parse_mask(row.get("mask_labels", "[]")),
                                weight_1wl=float(row.get("weight_1wl", 0.5)),
                                hard_blend=float(row.get("context_blend", 0.0)),
                                gamma=float(row.get("gamma", 1.0)),
                                svm_acc=float(row.get("test_acc_mean", float("nan"))),
                                svm_std=float(row.get("test_acc_std", float("nan"))),
                                source=source,
                            )
                        )
                    except (TypeError, ValueError):
                        continue
        except OSError:
            continue

    rows = [row for row in rows if math.isfinite(row.svm_acc)]
    rows.sort(key=lambda item: (item.svm_acc, -item.svm_std), reverse=True)
    unique: list[CandidateConfig] = []
    seen: set[tuple] = set()
    for row in rows:
        key = (row.variant, row.h1, row.h2, row.mask, round(row.weight_1wl, 6), round(row.hard_blend, 6), round(row.gamma, 6))
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
        if len(unique) >= top_k:
            break
    if not unique and dataset in FALLBACK_CONFIGS:
        unique = [FALLBACK_CONFIGS[dataset]]
    return unique[:top_k]


def resolve_models_for_dataset(model_args: list[str], dataset_name: str) -> list[str]:
    if not model_args or model_args == ["auto"]:
        return MODEL_HINTS.get(dataset_name, ["gin", "dgcnn", "gcn"])
    models: list[str] = []
    for item in model_args:
        item = item.lower()
        if item == "all":
            models.extend(ALL_MODELS)
        elif item == "auto":
            models.extend(MODEL_HINTS.get(dataset_name, ["gin", "dgcnn", "gcn"]))
        elif item in ALL_MODELS:
            models.append(item)
        else:
            raise ValueError(f"unknown model: {item}; available={ALL_MODELS + ['auto', 'all']}")
    return list(dict.fromkeys(models))


def make_train_args(
    args: argparse.Namespace,
    *,
    affinity_mode: str,
    node_label_mask_name: str,
    learn_order_scalars: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        wl2_pair_mode=getattr(args, "wl2_pair_mode", "ordered"),
        affinity_dropout=args.affinity_dropout,
        affinity_hidden_dim=args.affinity_hidden_dim,
        affinity_mode=affinity_mode,
        affinity_supervision_weight=args.affinity_supervision_weight,
        learn_order_scalars=bool(learn_order_scalars),
        batch_size=args.batch_size,
        contrastive_tau=args.contrastive_tau,
        contrastive_weight=args.contrastive_weight,
        cv_folds=args.cv_folds,
        cv_fold_index=None,
        cv_protocol=args.cv_protocol,
        dropout=args.dropout,
        epochs=args.epochs,
        gat_heads=args.gat_heads,
        hard_logit_boost=args.hard_logit_boost,
        hard_margin=args.hard_margin,
        hard_margin_weight=args.hard_margin_weight,
        negative_schemes=args.negative_schemes,
        negative_noise_std=args.negative_noise_std,
        negative_noise_samples=args.negative_noise_samples,
        negative_noise_max_ratio=args.negative_noise_max_ratio,
        random_negative_weight=args.random_negative_weight,
        hard_negative_noise_weight=args.hard_negative_noise_weight,
        dimdrop_negative_weight=args.dimdrop_negative_weight,
        projected_negative_weight=args.projected_negative_weight,
        projected_negative_alpha=args.projected_negative_alpha,
        projected_negative_beta=args.projected_negative_beta,
        projected_negative_semantic_margin=args.projected_negative_semantic_margin,
        dimdrop_top_frac=args.dimdrop_top_frac,
        dimdrop_loss_margin=args.dimdrop_loss_margin,
        independent_noise_multiplier=args.independent_noise_multiplier,
        adaptive_important_noise_multiplier=args.adaptive_important_noise_multiplier,
        adaptive_unimportant_noise_multiplier=args.adaptive_unimportant_noise_multiplier,
        balanced_mixup_alpha=args.balanced_mixup_alpha,
        balanced_mixup_noise_std=args.balanced_mixup_noise_std,
        ambiguous_negative_suppression=args.ambiguous_negative_suppression,
        reliable_negative_power=args.reliable_negative_power,
        reliable_negative_floor=args.reliable_negative_floor,
        reliable_prototype_weight=args.reliable_prototype_weight,
        reliable_uniformity_weight=args.reliable_uniformity_weight,
        negative_weight_warmup_epochs=args.negative_weight_warmup_epochs,
        negative_weight_start_scale=args.negative_weight_start_scale,
        semantic_negative_k=args.semantic_negative_k,
        semantic_negative_bandwidth=args.semantic_negative_bandwidth,
        semantic_negative_max_overshoot=args.semantic_negative_max_overshoot,
        semantic_negative_mix=args.semantic_negative_mix,
        semantic_negative_temperature=args.semantic_negative_temperature,
        semantic_logit_margin=args.semantic_logit_margin,
        semantic_negative_std_scale=args.semantic_negative_std_scale,
        semantic_negative_min_gap=args.semantic_negative_min_gap,
        semantic_bridge_alpha=args.semantic_bridge_alpha,
        semantic_positive_quantile=args.semantic_positive_quantile,
        disagreement_weight=args.disagreement_weight,
        disagreement_candidates=args.disagreement_candidates,
        disagreement_min_strength=args.disagreement_min_strength,
        disagreement_max_strength=args.disagreement_max_strength,
        disagreement_metric_tau=args.disagreement_metric_tau,
        node_add_hard_negative_weight=getattr(args, "node_add_hard_negative_weight", 0.05),
        cross_class_node_add_hard_negative_weight=getattr(
            args, "cross_class_node_add_hard_negative_weight", 0.05
        ),
        cross_class_node_add_min_target_wl_similarity=getattr(
            args, "cross_class_node_add_min_target_wl_similarity", 0.4
        ),
        cross_class_node_add_min_wl_advantage=getattr(
            args, "cross_class_node_add_min_wl_advantage", 0.0
        ),
        node_add_candidates=getattr(args, "node_add_candidates", 4),
        node_add_edge_ratio=getattr(args, "node_add_edge_ratio", 0.1),
        node_add_class_label_bias=getattr(args, "node_add_class_label_bias", 0.8),
        node_add_informative_threshold=getattr(args, "node_add_informative_threshold", 0.05),
        node_add_wl_iterations=getattr(args, "node_add_wl_iterations", 3),
        node_add_wl2_iterations=getattr(args, "node_add_wl2_iterations", 1),
        node_add_max_wl_candidates_per_anchor=getattr(
            args, "node_add_max_wl_candidates_per_anchor", 0
        ),
        node_add_max_wl_anchors_per_batch=getattr(
            args, "node_add_max_wl_anchors_per_batch", 0
        ),
        node_add_min_embedding_similarity=getattr(args, "node_add_min_embedding_similarity", 0.5),
        node_add_min_wl_dissimilarity=getattr(args, "node_add_min_wl_dissimilarity", 0.2),
        node_add_negative_margin=getattr(args, "node_add_negative_margin", 0.2),
        node_add_temperature=getattr(args, "node_add_temperature", 0.1),
        node_add_validation_gradient_alignment=getattr(
            args, "node_add_validation_gradient_alignment", False
        ),
        node_add_validation_gradient_threshold=getattr(
            args, "node_add_validation_gradient_threshold", 0.0
        ),
        node_add_validation_gradient_scope=getattr(
            args, "node_add_validation_gradient_scope", "encoder"
        ),
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_epochs=args.early_stopping_min_epochs,
        early_stopping_min_delta=args.early_stopping_min_delta,
        save_learning_curves=args.save_learning_curves,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        lr_decay_gamma=args.lr_decay_gamma,
        lr_decay_step=args.lr_decay_step,
        node_label_mask_name=node_label_mask_name,
        node_label_mask_scope=args.node_label_mask_scope,
        wl_node_label_mask_name=node_label_mask_name if args.node_label_mask_scope in {"both", "wl"} else "none",
        gin_node_label_mask_name=node_label_mask_name if args.node_label_mask_scope in {"both", "gin"} else "none",
        num_layers=args.num_layers,
        pooling=args.pooling,
        projection_dim=args.projection_dim,
        save_models=False,
        seed=args.seed,
        sortpool_k=args.sortpool_k,
        splits=args.splits,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        weight_decay=args.weight_decay,
        wl_tau=args.wl_tau,
    )


def context_kernels_for_config(
    features_1: list[dict],
    features_2: list[dict],
    *,
    config: CandidateConfig,
    variant: ContextKernelVariant,
    args: argparse.Namespace,
    soft_device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict]:
    context_base_mode = getattr(args, "context_base_mode", "profile")
    if context_base_mode != "profile":
        # Keep the configured variant name so all other context/token settings
        # and deterministic seed offsets remain unchanged.  This override is
        # primarily for isolating color-embedding pretraining ablations.
        variant = replace(variant, base_mode=context_base_mode)
    context_weight = getattr(args, "context_weight", None)
    if context_weight is not None:
        # Keep the variant name (and therefore embedding seeds) unchanged.
        variant = replace(variant, context_weight=float(context_weight))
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
        seed=args.seed + stable_offset(config.variant) + config.h1 * 1009,
        device=soft_device,
        init_mode=args.soft_wl_init_mode,
        color_pair_kernel=args.color_pair_kernel,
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
        seed=args.seed + stable_offset(config.variant) + config.h2 * 2029,
        device=soft_device,
        init_mode=args.soft_wl_init_mode,
        color_pair_kernel=args.color_pair_kernel,
    )
    return normalize_kernel(K1), normalize_kernel(K2), {"1": info1, "2": info2}


def build_bundle_from_kernels(
    *,
    dataset_name: str,
    selected: np.ndarray,
    labels: np.ndarray,
    stats: np.ndarray,
    stat_names: list[str],
    stat_summaries: list[dict[str, float]],
    graph_sizes: np.ndarray,
    config: CandidateConfig,
    fusion: str,
    kernels: list[np.ndarray],
    raw_kernels: list[np.ndarray],
    kernel_names: list[str],
    args: argparse.Namespace,
    out_prefix: Path,
) -> dict:
    pair_masks = [np.ones_like(kernel, dtype=bool) for kernel in kernels]
    analyses: dict[str, dict] = {}
    covariances: dict[str, dict] = {}
    for name, kernel, pair_mask in zip(kernel_names, kernels, pair_masks):
        analyses[name] = analyze_kernel(kernel, labels, name, pair_mask=pair_mask)
        classes, cov = covariance_matrix(kernel, labels, pair_mask=pair_mask)
        covariances[name] = {"classes": classes.astype(int).tolist(), "matrix": cov.tolist()}

    informative_scores, class_scalers = compute_class_scalers(kernels, labels, kernel_pair_masks=pair_masks)
    hard_thresholds = compute_hard_threshold(
        kernels,
        labels,
        class_scalers,
        quantile=args.hard_quantile,
        kernel_pair_masks=pair_masks,
    )
    pair_features_raw, pair_features, pair_feature_names = pair_feature_bundle(kernels, kernel_names, stats, stat_names)

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    npz_path = out_prefix.with_suffix(".npz")
    metadata_path = out_prefix.with_suffix(".json")
    png_path = out_prefix.with_name(out_prefix.name + "_cov").with_suffix(".png")

    save_dict = {
        "ids": selected,
        "labels": labels,
        "orders": np.arange(1, len(kernels) + 1, dtype=int),
        "kernel_names": np.asarray(kernel_names),
        "informative_scores": informative_scores,
        "class_scalers": class_scalers,
        "class_weights": class_scalers,
        "hard_thresholds": hard_thresholds,
        "pair_features": pair_features,
        "pair_features_raw": pair_features_raw,
        "pair_feature_names": np.asarray(pair_feature_names),
        "kernel_pair_masks": np.stack(pair_masks, axis=0).astype(bool),
        "graph_structural_stats": stats,
        "graph_structural_stat_names": np.asarray(stat_names),
    }
    for idx, (raw_kernel, norm_kernel) in enumerate(zip(raw_kernels, kernels), start=1):
        save_dict[f"K_{idx}"] = raw_kernel
        save_dict[f"Knorm_{idx}"] = norm_kernel
    np.savez_compressed(npz_path, **save_dict)
    plot_wl_covariances(covariances, dataset_name, png_path)

    metadata = {
        "dataset": dataset_name,
        "selected_graphs": int(len(selected)),
        "label_distribution": label_distribution(labels),
        "graph_size": {
            "min": int(np.min(graph_sizes)),
            "max": int(np.max(graph_sizes)),
            "mean": float(np.mean(graph_sizes)),
        },
        "source_svm_config": asdict(config),
        "fusion": fusion,
        "kernel_names": kernel_names,
        "hard_quantile": float(args.hard_quantile),
        "hard_thresholds": hard_thresholds.tolist(),
        "class_scalers": class_scalers.tolist(),
        "analyses": analyses,
        "covariances": covariances,
        "pair_feature_names": pair_feature_names,
        "graph_structural_stat_names": stat_names,
        "graph_structural_stats_per_graph": stat_summaries,
        "npz": str(npz_path),
        "covariance_png": str(png_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return {
        "kernels": kernels,
        "kernel_names": kernel_names,
        "informative_scores": informative_scores,
        "class_scalers": class_scalers,
        "class_weights": class_scalers,
        "hard_thresholds": hard_thresholds,
        "pair_features": pair_features,
        "pair_features_raw": pair_features_raw,
        "pair_feature_names": pair_feature_names,
        "kernel_pair_masks": pair_masks,
        "graph_structural_stats": stats,
        "graph_structural_stat_names": stat_names,
        "graph_structural_stats_per_graph": stat_summaries,
        "npz": npz_path,
        "metadata": metadata_path,
        "covariance_png": png_path,
        "analyses": analyses,
        "covariances": covariances,
    }


def build_fusion_bundle(
    *,
    dataset_name: str,
    selected: np.ndarray,
    labels: np.ndarray,
    stats: np.ndarray,
    stat_names: list[str],
    stat_summaries: list[dict[str, float]],
    graph_sizes: np.ndarray,
    config_rank: int,
    config: CandidateConfig,
    fusion: str,
    K1_ctx: np.ndarray,
    K2_ctx: np.ndarray,
    K1_hard: np.ndarray,
    K2_hard: np.ndarray,
    args: argparse.Namespace,
    out_dir: Path,
) -> dict:
    if fusion == "hard_sep":
        kernels = [K1_hard, K2_hard]
        raw_kernels = kernels
        kernel_names = [
            f"exact hard 1-WL h={config.h1}",
            f"exact hard 2-WL h={config.h2} {args.wl2_pair_mode} pairs",
        ]
    elif fusion == "ca_sep":
        kernels = [K1_ctx, K2_ctx]
        raw_kernels = kernels
        kernel_names = [f"{config.variant} 1-WL h={config.h1}", f"{config.variant} 2-WL h={config.h2}"]
    elif fusion in {"ca_sep_sharp", "ca_learned"}:
        blend = float(config.hard_blend)
        K1 = sharpen_kernel(normalize_kernel((1.0 - blend) * K1_ctx + blend * K1_hard), config.gamma)
        K2 = sharpen_kernel(normalize_kernel((1.0 - blend) * K2_ctx + blend * K2_hard), config.gamma)
        kernels = [K1, K2]
        raw_kernels = kernels
        kernel_names = [
            f"{config.variant}+hard {config.gamma:g}x 1-WL h={config.h1}",
            f"{config.variant}+hard {config.gamma:g}x 2-WL h={config.h2}",
        ]
    elif fusion in {"ca_fused", "ca_fused_learned"}:
        blend = float(config.hard_blend)
        K1 = normalize_kernel((1.0 - blend) * K1_ctx + blend * K1_hard)
        K2 = normalize_kernel((1.0 - blend) * K2_ctx + blend * K2_hard)
        fused = sharpen_kernel(combine_two(K1, K2, config.weight_1wl), config.gamma)
        kernels = [fused]
        raw_kernels = kernels
        kernel_names = [f"{config.variant} fused w1={config.weight_1wl:g} hard={config.hard_blend:g} gamma={config.gamma:g}"]
    else:
        raise ValueError(f"unknown fusion: {fusion}; available={DEFAULT_FUSIONS + EXPERIMENTAL_FUSIONS}")

    prefix = out_dir / safe_name(dataset_name) / f"config{config_rank:02d}_{config.variant}_{mask_name(config.mask)}_h{config.h1}_{config.h2}" / fusion / "wl_context_gnn"
    return build_bundle_from_kernels(
        dataset_name=dataset_name,
        selected=selected,
        labels=labels,
        stats=stats,
        stat_names=stat_names,
        stat_summaries=stat_summaries,
        graph_sizes=graph_sizes,
        config=config,
        fusion=fusion,
        kernels=kernels,
        raw_kernels=raw_kernels,
        kernel_names=kernel_names,
        args=args,
        out_prefix=prefix,
    )


def result_row(
    record,
    *,
    config_rank: int,
    config: CandidateConfig,
    fusion: str,
    affinity_mode: str,
    source: str,
    train_args: argparse.Namespace | SimpleNamespace | None = None,
) -> dict:
    row = asdict(record)
    row.update(
        {
            "config_rank": int(config_rank),
            "context_variant": config.variant,
            "fusion": fusion,
            "affinity_mode": affinity_mode,
            "learn_order_scalars": bool(
                getattr(train_args, "learn_order_scalars", False)
            ),
            "h1": int(config.h1),
            "h2": int(config.h2),
            "mask": json.dumps(list(config.mask)),
            "svm_acc": float(config.svm_acc),
            "svm_std": float(config.svm_std),
            "candidate_source": source,
        }
    )
    if fusion in {"ca_fused", "ca_fused_learned"}:
        row["weight_1wl"] = float(config.weight_1wl)
    if fusion in {"ca_sep_sharp", "ca_learned", "ca_fused", "ca_fused_learned"}:
        row["hard_blend"] = float(config.hard_blend)
        row["gamma"] = float(config.gamma)
    if train_args is not None:
        row.update(
            {
                "hidden_dim": int(train_args.hidden_dim),
                "wl2_pair_mode": getattr(train_args, "wl2_pair_mode", "ordered"),
                "num_layers": int(train_args.num_layers),
                "dropout": float(train_args.dropout),
                "projection_dim": int(train_args.projection_dim),
                "sortpool_k": int(train_args.sortpool_k),
                "negative_schemes": json.dumps(list(train_args.negative_schemes)),
                "disagreement_weight": float(train_args.disagreement_weight),
                "disagreement_candidates": int(train_args.disagreement_candidates),
                "disagreement_min_strength": float(train_args.disagreement_min_strength),
                "disagreement_max_strength": float(train_args.disagreement_max_strength),
                "disagreement_metric_tau": float(train_args.disagreement_metric_tau),
                "node_add_hard_negative_weight": float(train_args.node_add_hard_negative_weight),
                "cross_class_node_add_hard_negative_weight": float(
                    train_args.cross_class_node_add_hard_negative_weight
                ),
                "cross_class_node_add_min_target_wl_similarity": float(
                    train_args.cross_class_node_add_min_target_wl_similarity
                ),
                "cross_class_node_add_min_wl_advantage": float(
                    train_args.cross_class_node_add_min_wl_advantage
                ),
                "node_add_candidates": int(train_args.node_add_candidates),
                "node_add_edge_ratio": float(train_args.node_add_edge_ratio),
                "node_add_class_label_bias": float(train_args.node_add_class_label_bias),
                "node_add_informative_threshold": float(train_args.node_add_informative_threshold),
                "node_add_wl_iterations": int(train_args.node_add_wl_iterations),
                "node_add_wl2_iterations": int(train_args.node_add_wl2_iterations),
                "node_add_max_wl_candidates_per_anchor": int(
                    train_args.node_add_max_wl_candidates_per_anchor
                ),
                "node_add_max_wl_anchors_per_batch": int(
                    train_args.node_add_max_wl_anchors_per_batch
                ),
                "node_add_min_embedding_similarity": float(train_args.node_add_min_embedding_similarity),
                "node_add_min_wl_dissimilarity": float(train_args.node_add_min_wl_dissimilarity),
                "node_add_negative_margin": float(train_args.node_add_negative_margin),
                "node_add_temperature": float(train_args.node_add_temperature),
                "early_stopping_patience": int(train_args.early_stopping_patience),
                "early_stopping_min_epochs": int(train_args.early_stopping_min_epochs),
                "early_stopping_min_delta": float(train_args.early_stopping_min_delta),
            }
        )
    return row


def summarize_rows(rows: list[dict]) -> list[dict]:
    summary: list[dict] = []
    for dataset in sorted({row["dataset"] for row in rows}):
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        best = max(dataset_rows, key=lambda item: (float(item["test_acc_mean"]), -float(item["test_acc_std"])))
        summary.append(
            {
                "dataset": dataset,
                "runs": len(dataset_rows),
                "best_model": best["model"],
                "best_fusion": best["fusion"],
                "best_context_variant": best["context_variant"],
                "best_h1": best["h1"],
                "best_h2": best["h2"],
                "best_mask": best["mask"],
                "best_test_acc_mean": float(best["test_acc_mean"]),
                "best_test_acc_std": float(best["test_acc_std"]),
                "best_val_acc_mean": float(best["val_acc_mean"]),
                "svm_acc_for_config": float(best["svm_acc"]),
                "best_wl_npz": best["wl_npz"],
            }
        )
    return summary


def write_report(out_dir: Path, args: argparse.Namespace, rows: list[dict], failures: list[dict]) -> Path:
    report_path = out_dir / "CONTEXT_AWARE_GNN_BACKBONE_SEARCH.md"
    summary = summarize_rows(rows) if rows else []
    lines = [
        "# Context-Aware WL + GNN Backbone Search",
        "",
        "This run replaces the precomputed-kernel SVM with trainable GNN classifier backbones.",
        "",
        "## Configuration",
        "",
        f"- Datasets: {', '.join(args.datasets)}",
        f"- Models request: {'per-dataset best context GNN' if getattr(args, 'use_best_gnn_configs', False) else ', '.join(args.models)}",
        f"- Fusions: {'per-dataset best context GNN' if getattr(args, 'use_best_gnn_configs', False) else ', '.join(args.fusions)}",
        f"- Best context GNN configs: {args.best_gnn_config_csv if getattr(args, 'use_best_gnn_configs', False) else 'disabled'}",
        f"- Top SVM configs per dataset: {args.top_configs_per_dataset}",
        f"- CV/epochs: {args.cv_folds}-fold {args.cv_protocol}, {args.epochs} epochs",
        f"- Hidden/layers/dropout: {'per-dataset best context GNN' if getattr(args, 'use_best_gnn_configs', False) else f'{args.hidden_dim}/{args.num_layers}/{args.dropout}'}",
        f"- Negative schemes: {', '.join(args.negative_schemes) if args.negative_schemes else 'none'}",
        f"- Negative noise std/samples/max-ratio: {args.negative_noise_std}/{args.negative_noise_samples}/{args.negative_noise_max_ratio}",
        f"- Negative weights random/hard/dimdrop/projected: {args.random_negative_weight}/{args.hard_negative_noise_weight}/{args.dimdrop_negative_weight}/{args.projected_negative_weight}",
        f"- Projected hard alpha/beta/semantic-margin: {args.projected_negative_alpha}/{args.projected_negative_beta}/{args.projected_negative_semantic_margin}",
        f"- Dimdrop top-frac/loss-margin/independent-multiplier: {args.dimdrop_top_frac}/{args.dimdrop_loss_margin}/{args.independent_noise_multiplier}",
        f"- Adaptive dim important/unimportant multipliers: {args.adaptive_important_noise_multiplier}/{args.adaptive_unimportant_noise_multiplier}",
        f"- Balanced mixup alpha/noise-std: {args.balanced_mixup_alpha}/{args.balanced_mixup_noise_std}",
        f"- Ambiguous negative suppression: {args.ambiguous_negative_suppression}",
        f"- Reliable negative power/floor/prototype/uniformity: {args.reliable_negative_power}/{args.reliable_negative_floor}/{args.reliable_prototype_weight}/{args.reliable_uniformity_weight}",
        f"- Negative weight warmup/start-scale: {args.negative_weight_warmup_epochs}/{args.negative_weight_start_scale}",
        f"- Disagreement candidates/strength/tau/weight: {args.disagreement_candidates}/{args.disagreement_min_strength}-{args.disagreement_max_strength}/{args.disagreement_metric_tau}/{args.disagreement_weight}",
        f"- Node-add candidates/edge-ratio/label-bias/weight: {args.node_add_candidates}/{args.node_add_edge_ratio}/{args.node_add_class_label_bias}/{args.node_add_hard_negative_weight}",
        f"- Cross-class node-add weight/target-WL-sim/target-advantage gates: {args.cross_class_node_add_hard_negative_weight}/{args.cross_class_node_add_min_target_wl_similarity}/{args.cross_class_node_add_min_wl_advantage}",
        f"- Node-add informative/1-WL-depth/2-WL-depth/WL-candidates-per-anchor/WL-anchors-per-batch/GNN-sim/joint-WL-dissim gates: {args.node_add_informative_threshold}/{args.node_add_wl_iterations}/{args.node_add_wl2_iterations}/{args.node_add_max_wl_candidates_per_anchor}/{args.node_add_max_wl_anchors_per_batch}/{args.node_add_min_embedding_similarity}/{args.node_add_min_wl_dissimilarity}",
        f"- Early stopping patience/min-epochs/min-delta: {args.early_stopping_patience}/{args.early_stopping_min_epochs}/{args.early_stopping_min_delta}",
        f"- Save learning curves: {args.save_learning_curves}",
        "",
        "## Best By Dataset",
        "",
        "| Dataset | Best GNN | Fusion | Context Variant | h1 | h2 | Mask | Test Acc | SVM Config Acc |",
        "|---|---|---|---|---:|---:|---|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['dataset']} | {row['best_model']} | {row['best_fusion']} | {row['best_context_variant']} | "
            f"{row['best_h1']} | {row['best_h2']} | `{row['best_mask']}` | "
            f"{row['best_test_acc_mean']:.4f} +/- {row['best_test_acc_std']:.4f} | "
            f"{row['svm_acc_for_config']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Top Runs",
            "",
            "| Dataset | Model | Fusion | Variant | h | Mask | Test Acc | Val Acc | Seconds |",
            "|---|---|---|---|---|---|---:|---:|---:|",
        ]
    )
    for row in sorted(rows, key=lambda item: (item["dataset"], -float(item["test_acc_mean"]), float(item["test_acc_std"])))[:80]:
        lines.append(
            f"| {row['dataset']} | {row['model']} | {row['fusion']} | {row['context_variant']} | "
            f"{row['h1']}/{row['h2']} | `{row['mask']}` | "
            f"{float(row['test_acc_mean']):.4f} +/- {float(row['test_acc_std']):.4f} | "
            f"{float(row['val_acc_mean']):.4f} +/- {float(row['val_acc_std']):.4f} | "
            f"{float(row['train_seconds']):.1f} |"
        )
    if failures:
        lines.extend(["", "## Failures", ""])
        for failure in failures:
            lines.append(f"- {failure}")
    lines.extend(
        [
            "",
            "## Output Files",
            "",
            f"- Rows CSV: `{(out_dir / 'context_aware_gnn_rows.csv').as_posix()}`",
            f"- Summary CSV: `{(out_dir / 'context_aware_gnn_summary.csv').as_posix()}`",
            f"- Candidates JSON: `{(out_dir / 'candidate_configs.json').as_posix()}`",
            f"- This report: `{report_path.as_posix()}`",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def run_dataset(dataset_name: str, args: argparse.Namespace, out_dir: Path) -> tuple[list[dict], list[dict]]:
    args = specialize_args_for_dataset(args, dataset_name)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    soft_device = resolve_soft_wl_device(args.soft_wl_device, args.no_cuda)
    dataset = TUDataset(root=str(args.data_root), name=dataset_name)
    selected = np.arange(len(dataset), dtype=int)
    labels = np.asarray([int(dataset[int(i)].y.item()) for i in selected], dtype=int)
    models = resolve_models_for_dataset(args.models, dataset_name)
    candidates = select_candidate_configs(dataset_name, args)
    if not candidates:
        raise RuntimeError(f"no context-aware candidate configs found for {dataset_name}")

    rows: list[dict] = []
    failures: list[dict] = []
    candidate_rows = [asdict(item) for item in candidates]
    dataset_dir = out_dir / safe_name(dataset_name)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "candidate_configs.json").write_text(json.dumps(candidate_rows, indent=2, default=str), encoding="utf-8")

    print(
        f"{dataset_name}: device={device}; soft_device={soft_device}; models={models}; "
        f"candidates={len(candidates)}; labels={label_distribution(labels)}",
        flush=True,
    )
    for config_rank, config in enumerate(candidates, start=1):
        try:
            variant = CONTEXT_KERNEL_VARIANTS[config.variant]
            wl_mask = set(config.mask) if args.node_label_mask_scope in {"both", "wl"} else set()
            gin_mask = set(config.mask) if args.node_label_mask_scope in {"both", "gin"} else set()
            node_label_mask_name = mask_name(config.mask)
            graphs = [build_labeled_graph(dataset[int(i)], node_label_mask=wl_mask) for i in selected]
            stats, stat_names, stat_summaries = structural_stats(graphs)
            graph_sizes = np.asarray([graph_size(graph) for graph in graphs], dtype=np.int64)
            print(
                f"{dataset_name}: config {config_rank}/{len(candidates)} {config.variant} "
                f"h=({config.h1},{config.h2}) mask={list(config.mask)} "
                f"wl2_mode={args.wl2_mode} pair_mode={args.wl2_pair_mode} svm={config.svm_acc:.4f}",
                flush=True,
            )
            features_1 = wl1_features(graphs, config.h1)
            if args.wl2_mode == "wl1_proxy":
                features_2 = wl1_features(graphs, config.h2)
            else:
                features_2 = wl2_features(graphs, config.h2, pair_mode=args.wl2_pair_mode)
            K1_hard = hard_kernel_from_features_fast(features_1)
            K2_hard = hard_kernel_from_features_fast(features_2)
            start = time.time()
            K1_ctx, K2_ctx, context_info = context_kernels_for_config(
                features_1,
                features_2,
                config=config,
                variant=variant,
                args=args,
                soft_device=soft_device,
            )
            context_info["feature_bank_1"] = f"WL1(h={config.h1})"
            context_info["feature_bank_2"] = (
                f"WL1(h={config.h2}) scalable proxy"
                if args.wl2_mode == "wl1_proxy"
                else f"WL2(h={config.h2}) exact {args.wl2_pair_mode} pairs"
            )
            context_info["wl2_pair_mode"] = args.wl2_pair_mode
            context_info_path = dataset_dir / f"config{config_rank:02d}_{config.variant}_{mask_name(config.mask)}_context_info.json"
            context_info_path.write_text(json.dumps(context_info, indent=2, default=str), encoding="utf-8")
            print(f"{dataset_name}: context kernels ready in {time.time() - start:.1f}s", flush=True)

            bundles: dict[str, dict] = {}
            for fusion in args.fusions:
                bundles[fusion] = build_fusion_bundle(
                    dataset_name=dataset_name,
                    selected=selected,
                    labels=labels,
                    stats=stats,
                    stat_names=stat_names,
                    stat_summaries=stat_summaries,
                    graph_sizes=graph_sizes,
                    config_rank=config_rank,
                    config=config,
                    fusion=fusion,
                    K1_ctx=K1_ctx,
                    K2_ctx=K2_ctx,
                    K1_hard=K1_hard,
                    K2_hard=K2_hard,
                    args=args,
                    out_dir=out_dir,
                )

            baseline_done: set[str] = set()
            for model_type in models:
                data_list, in_dim, edge_dim = preprocess_data_list(
                    dataset,
                    selected,
                    dataset_name=dataset_name,
                    model_type=model_type,
                    degree_cap=args.degree_cap,
                    feature_policy=args.feature_policy,
                    node_label_mask=gin_mask,
                )
                if args.include_baseline and model_type not in baseline_done:
                    train_args = make_train_args(args, affinity_mode="fixed", node_label_mask_name=node_label_mask_name)
                    train_args.experiment_tag = "baseline"
                    record = train_variant(
                        dataset_name=dataset_name,
                        data_list=data_list,
                        labels=labels,
                        model_type=model_type,
                        in_dim=in_dim,
                        edge_dim=edge_dim,
                        num_classes=int(dataset.num_classes),
                        wl_bundle=None,
                        use_contrastive=False,
                        args=train_args,
                        out_dir=dataset_dir,
                        device=device,
                    )
                    record.total_graphs = len(dataset)
                    row = result_row(
                        record,
                        config_rank=config_rank,
                        config=config,
                        fusion="baseline",
                        affinity_mode="none",
                        source=config.source,
                        train_args=train_args,
                    )
                    rows.append(row)
                    baseline_done.add(model_type)
                    write_csv(dataset_dir / "context_aware_gnn_rows.partial.csv", rows)
                for fusion, wl_bundle in bundles.items():
                    affinity_mode = "learned" if fusion in {"ca_learned", "ca_fused_learned"} else "fixed"
                    train_args = make_train_args(
                        args,
                        affinity_mode=affinity_mode,
                        node_label_mask_name=node_label_mask_name,
                        learn_order_scalars=fusion == "ca_sep",
                    )
                    train_args.experiment_tag = fusion
                    record = train_variant(
                        dataset_name=dataset_name,
                        data_list=data_list,
                        labels=labels,
                        model_type=model_type,
                        in_dim=in_dim,
                        edge_dim=edge_dim,
                        num_classes=int(dataset.num_classes),
                        wl_bundle=wl_bundle,
                        use_contrastive=True,
                        args=train_args,
                        out_dir=dataset_dir,
                        device=device,
                    )
                    record.total_graphs = len(dataset)
                    row = result_row(
                        record,
                        config_rank=config_rank,
                        config=config,
                        fusion=fusion,
                        affinity_mode=affinity_mode,
                        source=config.source,
                        train_args=train_args,
                    )
                    rows.append(row)
                    write_csv(dataset_dir / "context_aware_gnn_rows.partial.csv", rows)
                    (dataset_dir / "context_aware_gnn_rows.partial.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
                    print(
                        f"{dataset_name}/{model_type}/{fusion}: "
                        f"test={record.test_acc_mean:.4f} +/- {record.test_acc_std:.4f}",
                        flush=True,
                    )
        except Exception as exc:
            failure = {"dataset": dataset_name, "config_rank": config_rank, "message": str(exc)}
            failures.append(failure)
            print(f"{dataset_name}: FAILED config {config_rank}: {exc}", flush=True)

    if rows:
        write_csv(dataset_dir / "context_aware_gnn_rows.csv", rows)
        write_csv(dataset_dir / "context_aware_gnn_summary.csv", summarize_rows(rows))
        (dataset_dir / "context_aware_gnn_rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        (dataset_dir / "context_aware_gnn_summary.json").write_text(json.dumps(summarize_rows(rows), indent=2), encoding="utf-8")
        write_report(dataset_dir, args, rows, failures)
    if failures:
        (dataset_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    return rows, failures


def run_sequential(args: argparse.Namespace) -> list[dict]:
    out_dir = args.runs_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    all_rows: list[dict] = []
    all_failures: list[dict] = []
    candidates: dict[str, list[dict]] = {}
    for dataset_name in args.datasets:
        dataset_args = specialize_args_for_dataset(args, dataset_name)
        dataset_candidates = select_candidate_configs(dataset_name, dataset_args)
        candidates[dataset_name] = [asdict(item) for item in dataset_candidates]
    (out_dir / "candidate_configs.json").write_text(json.dumps(candidates, indent=2, default=str), encoding="utf-8")

    for dataset_name in args.datasets:
        try:
            rows, failures = run_dataset(dataset_name, args, out_dir)
            all_rows.extend(rows)
            all_failures.extend(failures)
            write_csv(out_dir / "context_aware_gnn_rows.partial.csv", all_rows)
            write_csv(out_dir / "context_aware_gnn_summary.partial.csv", summarize_rows(all_rows))
        except Exception as exc:
            failure = {"dataset": dataset_name, "message": str(exc)}
            all_failures.append(failure)
            print(f"{dataset_name}: FAILED/SKIPPED: {exc}", flush=True)

    if not all_rows:
        raise RuntimeError(f"no successful context-aware GNN rows; failures={all_failures}")
    write_csv(out_dir / "context_aware_gnn_rows.csv", all_rows)
    write_csv(out_dir / "context_aware_gnn_summary.csv", summarize_rows(all_rows))
    (out_dir / "context_aware_gnn_rows.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    (out_dir / "context_aware_gnn_summary.json").write_text(json.dumps(summarize_rows(all_rows), indent=2), encoding="utf-8")
    if all_failures:
        (out_dir / "failures.json").write_text(json.dumps(all_failures, indent=2), encoding="utf-8")
    report = write_report(out_dir, args, all_rows, all_failures)
    print(f"Saved aggregate report to {report}", flush=True)
    return all_rows


def worker_command(args: argparse.Namespace, dataset_name: str, out_root: Path) -> list[str]:
    args = specialize_args_for_dataset(args, dataset_name)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--datasets",
        dataset_name,
        "--data-root",
        str(args.data_root),
        "--runs-dir",
        str(out_root),
        "--svm-runs-dir",
        str(args.svm_runs_dir),
        "--best-gnn-config-csv",
        str(args.best_gnn_config_csv),
        "--run-name",
        f"{safe_name(dataset_name)}",
        "--seed",
        str(args.seed),
        "--top-configs-per-dataset",
        str(args.top_configs_per_dataset),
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
        "--sortpool-k",
        str(args.sortpool_k),
        "--gat-heads",
        str(args.gat_heads),
        "--projection-dim",
        str(args.projection_dim),
        "--lr",
        str(args.lr),
        "--lr-decay-step",
        str(args.lr_decay_step),
        "--lr-decay-gamma",
        str(args.lr_decay_gamma),
        "--weight-decay",
        str(args.weight_decay),
        "--feature-policy",
        args.feature_policy,
        "--degree-cap",
        str(args.degree_cap),
        "--node-label-mask-scope",
        args.node_label_mask_scope,
        "--context-dim",
        str(args.context_dim),
        "--wl2-mode",
        args.wl2_mode,
        "--wl2-pair-mode",
        args.wl2_pair_mode,
        "--context-alpha",
        str(args.context_alpha),
        "--color-pair-kernel",
        args.color_pair_kernel,
        "--context-base-mode",
        args.context_base_mode,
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
        args.soft_wl_device,
        "--contrastive-weight",
        str(args.contrastive_weight),
        "--contrastive-tau",
        str(args.contrastive_tau),
        "--wl-tau",
        str(args.wl_tau),
        "--hard-quantile",
        str(args.hard_quantile),
        "--hard-logit-boost",
        str(args.hard_logit_boost),
        "--hard-margin",
        str(args.hard_margin),
        "--hard-margin-weight",
        str(args.hard_margin_weight),
        "--negative-noise-std",
        str(args.negative_noise_std),
        "--negative-noise-samples",
        str(args.negative_noise_samples),
        "--negative-noise-max-ratio",
        str(args.negative_noise_max_ratio),
        "--random-negative-weight",
        str(args.random_negative_weight),
        "--hard-negative-noise-weight",
        str(args.hard_negative_noise_weight),
        "--dimdrop-negative-weight",
        str(args.dimdrop_negative_weight),
        "--projected-negative-weight",
        str(args.projected_negative_weight),
        "--projected-negative-alpha",
        str(args.projected_negative_alpha),
        "--projected-negative-beta",
        str(args.projected_negative_beta),
        "--projected-negative-semantic-margin",
        str(args.projected_negative_semantic_margin),
        "--dimdrop-top-frac",
        str(args.dimdrop_top_frac),
        "--dimdrop-loss-margin",
        str(args.dimdrop_loss_margin),
        "--independent-noise-multiplier",
        str(args.independent_noise_multiplier),
        "--adaptive-important-noise-multiplier",
        str(args.adaptive_important_noise_multiplier),
        "--adaptive-unimportant-noise-multiplier",
        str(args.adaptive_unimportant_noise_multiplier),
        "--balanced-mixup-alpha",
        str(args.balanced_mixup_alpha),
        "--balanced-mixup-noise-std",
        str(args.balanced_mixup_noise_std),
        "--ambiguous-negative-suppression",
        str(args.ambiguous_negative_suppression),
        "--reliable-negative-power",
        str(args.reliable_negative_power),
        "--reliable-negative-floor",
        str(args.reliable_negative_floor),
        "--reliable-prototype-weight",
        str(args.reliable_prototype_weight),
        "--reliable-uniformity-weight",
        str(args.reliable_uniformity_weight),
        "--reliable-prototype-temperature",
        str(args.reliable_prototype_temperature),
        "--anchor-gate-temperature",
        str(args.anchor_gate_temperature),
        "--negative-anchor-budget",
        str(args.negative_anchor_budget),
        "--negative-weight-warmup-epochs",
        str(args.negative_weight_warmup_epochs),
        "--negative-weight-start-scale",
        str(args.negative_weight_start_scale),
        "--semantic-negative-k",
        str(args.semantic_negative_k),
        "--semantic-negative-bandwidth",
        str(args.semantic_negative_bandwidth),
        "--semantic-negative-max-overshoot",
        str(args.semantic_negative_max_overshoot),
        "--semantic-negative-mix",
        str(args.semantic_negative_mix),
        "--semantic-negative-temperature",
        str(args.semantic_negative_temperature),
        "--semantic-logit-margin",
        str(args.semantic_logit_margin),
        "--semantic-negative-std-scale",
        str(args.semantic_negative_std_scale),
        "--semantic-negative-min-gap",
        str(args.semantic_negative_min_gap),
        "--semantic-bridge-alpha",
        str(args.semantic_bridge_alpha),
        "--semantic-positive-quantile",
        str(args.semantic_positive_quantile),
        "--disagreement-weight",
        str(args.disagreement_weight),
        "--disagreement-candidates",
        str(args.disagreement_candidates),
        "--disagreement-min-strength",
        str(args.disagreement_min_strength),
        "--disagreement-max-strength",
        str(args.disagreement_max_strength),
        "--disagreement-metric-tau",
        str(args.disagreement_metric_tau),
        "--node-add-hard-negative-weight",
        str(args.node_add_hard_negative_weight),
        "--cross-class-node-add-hard-negative-weight",
        str(args.cross_class_node_add_hard_negative_weight),
        "--cross-class-node-add-min-target-wl-similarity",
        str(args.cross_class_node_add_min_target_wl_similarity),
        "--cross-class-node-add-min-wl-advantage",
        str(args.cross_class_node_add_min_wl_advantage),
        "--node-add-candidates",
        str(args.node_add_candidates),
        "--node-add-edge-ratio",
        str(args.node_add_edge_ratio),
        "--node-add-class-label-bias",
        str(args.node_add_class_label_bias),
        "--node-add-informative-threshold",
        str(args.node_add_informative_threshold),
        "--node-add-wl-iterations",
        str(args.node_add_wl_iterations),
        "--node-add-wl2-iterations",
        str(args.node_add_wl2_iterations),
        "--node-add-max-wl-candidates-per-anchor",
        str(args.node_add_max_wl_candidates_per_anchor),
        "--node-add-max-wl-anchors-per-batch",
        str(args.node_add_max_wl_anchors_per_batch),
        "--node-add-min-embedding-similarity",
        str(args.node_add_min_embedding_similarity),
        "--node-add-min-wl-dissimilarity",
        str(args.node_add_min_wl_dissimilarity),
        "--node-add-negative-margin",
        str(args.node_add_negative_margin),
        "--node-add-temperature",
        str(args.node_add_temperature),
        "--node-add-validation-gradient-threshold",
        str(args.node_add_validation_gradient_threshold),
        "--node-add-validation-gradient-scope",
        args.node_add_validation_gradient_scope,
        "--early-stopping-patience",
        str(args.early_stopping_patience),
        "--early-stopping-min-epochs",
        str(args.early_stopping_min_epochs),
        "--early-stopping-min-delta",
        str(args.early_stopping_min_delta),
        "--affinity-hidden-dim",
        str(args.affinity_hidden_dim),
        "--affinity-dropout",
        str(args.affinity_dropout),
        "--affinity-supervision-weight",
        str(args.affinity_supervision_weight),
    ]
    cmd.extend(["--models", *args.models])
    cmd.extend(["--fusions", *args.fusions])
    if args.negative_schemes:
        cmd.extend(["--negative-schemes", *args.negative_schemes])
    if args.include_baseline:
        cmd.append("--include-baseline")
    if args.save_learning_curves:
        cmd.append("--save-learning-curves")
    if args.node_add_validation_gradient_alignment:
        cmd.append("--node-add-validation-gradient-alignment")
    if args.no_cuda:
        cmd.append("--no-cuda")
    if args.use_best_gnn_configs:
        cmd.append("--use-best-gnn-configs")
    if getattr(args, "context_weight", None) is not None:
        cmd.extend(["--context-weight", str(args.context_weight)])
    return cmd


def run_parallel(args: argparse.Namespace) -> list[dict]:
    out_dir = args.runs_dir / args.run_name
    workers_root = out_dir / "workers"
    logs_dir = out_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    workers_root.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")

    candidates = {}
    for dataset_name in args.datasets:
        dataset_args = specialize_args_for_dataset(args, dataset_name)
        candidates[dataset_name] = [asdict(item) for item in select_candidate_configs(dataset_name, dataset_args)]
    (out_dir / "candidate_configs.json").write_text(json.dumps(candidates, indent=2, default=str), encoding="utf-8")

    cuda_devices = args.cuda_devices if args.cuda_devices else [""]
    slots: queue.Queue[str] = queue.Queue()
    for idx in range(max(1, args.jobs)):
        slots.put(cuda_devices[idx % len(cuda_devices)])

    def run_task(dataset_name: str) -> tuple[str, int, Path]:
        cuda_id = slots.get()
        try:
            env = os.environ.copy()
            if cuda_id:
                env["CUDA_VISIBLE_DEVICES"] = str(cuda_id)
            elif args.no_cuda:
                env["CUDA_VISIBLE_DEVICES"] = ""
            log_path = logs_dir / f"{safe_name(dataset_name)}.log"
            cmd = worker_command(args, dataset_name, workers_root)
            with log_path.open("w", encoding="utf-8") as log_fh:
                proc = subprocess.run(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            return dataset_name, int(proc.returncode), log_path
        finally:
            slots.put(cuda_id)

    failures: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(run_task, dataset_name) for dataset_name in args.datasets]
        for future in as_completed(futures):
            dataset_name, code, log_path = future.result()
            status = "ok" if code == 0 else f"failed rc={code}"
            print(f"{dataset_name}: {status}; log={log_path}", flush=True)
            if code != 0:
                failures.append({"dataset": dataset_name, "returncode": code, "log": str(log_path)})

    rows: list[dict] = []
    for dataset_name in args.datasets:
        rows_path = workers_root / safe_name(dataset_name) / safe_name(dataset_name) / "context_aware_gnn_rows.json"
        if not rows_path.exists():
            rows_path = workers_root / safe_name(dataset_name) / "context_aware_gnn_rows.json"
        if rows_path.exists():
            rows.extend(json.loads(rows_path.read_text(encoding="utf-8")))

    if not rows:
        raise RuntimeError(f"no successful context-aware GNN workers; failures={failures}")
    write_csv(out_dir / "context_aware_gnn_rows.csv", rows)
    write_csv(out_dir / "context_aware_gnn_summary.csv", summarize_rows(rows))
    (out_dir / "context_aware_gnn_rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out_dir / "context_aware_gnn_summary.json").write_text(json.dumps(summarize_rows(rows), indent=2), encoding="utf-8")
    if failures:
        (out_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    report = write_report(out_dir, args, rows, failures)
    print(f"Saved aggregate report to {report}", flush=True)
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=DEFAULT_DATASETS)
    parser.add_argument("--models", nargs="*", default=["auto"])
    parser.add_argument("--fusions", nargs="*", default=DEFAULT_FUSIONS)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/TUDataset")
    parser.add_argument("--runs-dir", type=Path, default=CONTEXT_DIR / "runs")
    parser.add_argument("--svm-runs-dir", type=Path, default=CONTEXT_DIR / "runs")
    parser.add_argument("--best-gnn-config-csv", type=Path, default=ROOT / "configs/ca_gnn_current.csv")
    parser.add_argument("--per-dataset-negative-config", type=Path, default=None)
    parser.add_argument("--use-best-gnn-configs", action="store_true")
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--top-configs-per-dataset", type=int, default=2)
    parser.add_argument("--include-baseline", action="store_true")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-protocol", choices=["nested", "paper"], default="nested")
    parser.add_argument("--splits", type=int, default=1)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--pooling", choices=["auto", "add", "mean"], default="auto")
    parser.add_argument("--sortpool-k", type=int, default=30)
    parser.add_argument("--gat-heads", type=int, default=4)
    parser.add_argument("--projection-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr-decay-step", type=int, default=50)
    parser.add_argument("--lr-decay-gamma", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--degree-cap", type=int, default=100)
    parser.add_argument("--feature-policy", choices=["auto", "gin-paper", "degree", "constant", "provided"], default="gin-paper")
    parser.add_argument("--node-label-mask-scope", choices=["both", "wl", "gin"], default="both")
    parser.add_argument("--context-dim", type=int, default=128)
    parser.add_argument("--context-alpha", type=float, default=1.0)
    parser.add_argument(
        "--color-pair-kernel",
        choices=PAIRWISE_COLOR_KERNELS,
        default="graph_sum",
        help=(
            "Process every cross-graph color-token dot product before aggregation; "
            "graph_sum preserves the current implementation."
        ),
    )
    parser.add_argument(
        "--context-base-mode",
        choices=["profile", "random", "cooccur"],
        default="profile",
        help="Override only color-token base embedding construction; profile preserves the configured variant.",
    )
    parser.add_argument(
        "--context-weight", type=float, default=None,
        help="Override only the same-graph color context coefficient; 0 removes its addition while retaining scalar features and pooling.",
    )
    parser.add_argument("--wl2-pair-mode", choices=["auto", "ordered", "unordered"], default="auto",
                        help="auto reads the per-dataset best profile; explicit modes override it.")
    parser.add_argument(
        "--wl2-mode",
        choices=["exact", "wl1_proxy"],
        default="exact",
        help="Use exact 2-WL features or a scalable second 1-WL context bank.",
    )
    parser.add_argument("--soft-wl-epochs", type=int, default=5)
    parser.add_argument("--soft-wl-samples-per-graph", type=int, default=64)
    parser.add_argument("--soft-wl-negatives", type=int, default=5)
    parser.add_argument("--soft-wl-batch-size", type=int, default=65536)
    parser.add_argument("--soft-wl-lr", type=float, default=0.01)
    parser.add_argument("--soft-wl-temperature", type=float, default=1.0)
    parser.add_argument("--soft-wl-weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--soft-wl-init-mode", choices=["normal", "equal", "simplex", "orthogonal"], default="normal")
    parser.add_argument("--soft-wl-device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--contrastive-weight", type=float, default=0.1)
    parser.add_argument("--contrastive-tau", type=float, default=0.2)
    parser.add_argument("--wl-tau", type=float, default=0.2)
    parser.add_argument("--hard-quantile", type=float, default=0.9)
    parser.add_argument("--hard-logit-boost", type=float, default=1.0)
    parser.add_argument("--hard-margin", type=float, default=0.0)
    parser.add_argument("--hard-margin-weight", type=float, default=1.0)
    parser.add_argument(
        "--negative-schemes",
        nargs="*",
        choices=[
            "random_noise",
            "hard_noise",
            "stable_filtered_hard_noise",
            "contextual_semihard_noise",
            "contextual_bandpass_noise",
            "contextual_infonce_topk",
            "contextual_infonce_bandpass",
            "contextual_infonce_positive_band",
            "contextual_infonce_adaptive_band",
            "contextual_infonce_lcb_band",
            "contextual_infonce_lcb_consistent",
            "contextual_infonce_quantile_consistent",
            "contextual_infonce_curriculum_band",
            "contextual_infonce_adaptive_sparse",
            "contextual_infonce_lcb_sparse",
            "contextual_infonce_lcb_sparse_consistent",
            "contextual_infonce_lcb_kernel_consistent",
            "contextual_semantic_triplet",
            "contextual_semantic_mixup_nce",
            "contextual_semantic_curriculum_mixup_nce",
            "contextual_semantic_stopgrad_mixup_nce",
            "contextual_semantic_bridge_mixup_nce",
            "contextual_semantic_bridge_stopgrad_mixup_nce",
            "contextual_semantic_adaptive_margin",
            "contextual_semantic_logit_ranking",
            "contextual_semantic_curriculum_logit_ranking",
            "contextual_semantic_class_margin",
            "contextual_semantic_encoder_triplet",
            "contextual_infonce_positive_strata",
            "contextual_infonce_false_negative_suppression",
            "contextual_infonce_density_ratio",
            "contextual_infonce_debiased_ratio",
            "contextual_infonce_consistent_debiased",
            "contextual_progcl_absolute_weight",
            "contextual_progcl_relative_weight",
            "contextual_infonce_importance",
            "contextual_infonce_bandpass_importance",
            "contextual_infonce_reliable_importance",
            "contextual_infonce_stratified_hard",
            "contextual_infonce_stratified_bandpass",
            "contextual_infonce_stratified_reliable",
            "contextual_memory_topk",
            "contextual_memory_bandpass",
            "contextual_memory_reliable",
            "dimdrop_noise",
            "projected_hard_noise",
            "filtered_random_noise",
            "dimdrop_projected_noise",
            "adaptive_dim_projected_noise",
            "prototype_guarded_adaptive_dim_projected_noise",
            "balanced_hard_mixup",
            "prototype_margin",
            "compact_prototype_margin",
            "positive_prototype_compactness",
            "prototype_nce",
            "balanced_prototype_nce",
            "contextual_negative_prototype_nce",
            "ambiguous_hard_filter",
            "negative_uniformity",
            "anchor_negative_uniformity",
            "gated_anchor_negative_uniformity",
            "stable_gated_anchor_negative_uniformity",
            "thresholded_stable_gated_anchor_negative_uniformity",
            "stratified_stable_gated_anchor_negative_uniformity",
            "supervised_supcon",
            "reliable_negative_separation",
            "debiased_negative_uniformity",
            "prototype_reliable_uniformity",
            "safe_negative_uniformity",
            "ranked_negative_margin",
            "gated_ranked_negative_margin",
            "curriculum_diverse_negative_margin",
            "stable_anchor_negative_margin",
            "mochi_hard_mixup",
            "disagreement_augmentation",
            "node_addition_hard_negative",
            "cross_class_node_addition_hard_negative",
        ],
        default=[],
    )
    parser.add_argument("--negative-noise-std", type=float, default=0.05)
    parser.add_argument("--negative-noise-samples", type=int, default=1)
    parser.add_argument("--negative-noise-max-ratio", type=float, default=0.5)
    parser.add_argument("--random-negative-weight", type=float, default=0.2)
    parser.add_argument("--hard-negative-noise-weight", type=float, default=0.2)
    parser.add_argument("--dimdrop-negative-weight", type=float, default=0.2)
    parser.add_argument("--projected-negative-weight", type=float, default=0.2)
    parser.add_argument("--projected-negative-alpha", type=float, default=0.05)
    parser.add_argument("--projected-negative-beta", type=float, default=0.25)
    parser.add_argument("--projected-negative-semantic-margin", type=float, default=0.0)
    parser.add_argument("--dimdrop-top-frac", type=float, default=0.25)
    parser.add_argument("--dimdrop-loss-margin", type=float, default=0.02)
    parser.add_argument("--independent-noise-multiplier", type=float, default=3.0)
    parser.add_argument("--adaptive-important-noise-multiplier", type=float, default=2.0)
    parser.add_argument("--adaptive-unimportant-noise-multiplier", type=float, default=0.25)
    parser.add_argument("--balanced-mixup-alpha", type=float, default=0.2)
    parser.add_argument("--balanced-mixup-noise-std", type=float, default=0.0)
    parser.add_argument("--ambiguous-negative-suppression", type=float, default=0.5)
    parser.add_argument("--reliable-negative-power", type=float, default=1.0)
    parser.add_argument("--reliable-negative-floor", type=float, default=0.05)
    parser.add_argument("--reliable-prototype-weight", type=float, default=0.5)
    parser.add_argument("--reliable-uniformity-weight", type=float, default=1.0)
    parser.add_argument("--reliable-prototype-temperature", type=float, default=0.2)
    parser.add_argument("--anchor-gate-temperature", type=float, default=0.1)
    parser.add_argument("--negative-anchor-budget", type=float, default=0.05)
    parser.add_argument("--negative-weight-warmup-epochs", type=int, default=0)
    parser.add_argument("--negative-weight-start-scale", type=float, default=1.0)
    parser.add_argument("--semantic-negative-k", type=int, default=4)
    parser.add_argument("--semantic-negative-bandwidth", type=float, default=0.5)
    parser.add_argument("--semantic-negative-max-overshoot", type=float, default=0.0)
    parser.add_argument("--semantic-negative-mix", type=float, default=0.5)
    parser.add_argument("--semantic-negative-temperature", type=float, default=0.2)
    parser.add_argument("--semantic-logit-margin", type=float, default=0.2)
    parser.add_argument("--semantic-negative-std-scale", type=float, default=1.0)
    parser.add_argument("--semantic-negative-min-gap", type=float, default=0.0)
    parser.add_argument("--semantic-bridge-alpha", type=float, default=0.75)
    parser.add_argument("--semantic-positive-quantile", type=float, default=0.25)
    parser.add_argument("--disagreement-weight", type=float, default=0.1)
    parser.add_argument("--disagreement-candidates", type=int, default=8)
    parser.add_argument("--disagreement-min-strength", type=float, default=0.05)
    parser.add_argument("--disagreement-max-strength", type=float, default=0.35)
    parser.add_argument("--disagreement-metric-tau", type=float, default=0.5)
    parser.add_argument("--node-add-hard-negative-weight", type=float, default=0.05)
    parser.add_argument(
        "--cross-class-node-add-hard-negative-weight", type=float, default=0.05
    )
    parser.add_argument(
        "--cross-class-node-add-min-target-wl-similarity", type=float, default=0.4
    )
    parser.add_argument(
        "--cross-class-node-add-min-wl-advantage", type=float, default=0.0
    )
    parser.add_argument("--node-add-candidates", type=int, default=4)
    parser.add_argument("--node-add-edge-ratio", type=float, default=0.1)
    parser.add_argument("--node-add-class-label-bias", type=float, default=0.8)
    parser.add_argument("--node-add-informative-threshold", type=float, default=0.05)
    parser.add_argument("--node-add-wl-iterations", type=int, default=3)
    parser.add_argument("--node-add-wl2-iterations", type=int, default=1)
    parser.add_argument("--node-add-max-wl-candidates-per-anchor", type=int, default=0)
    parser.add_argument("--node-add-max-wl-anchors-per-batch", type=int, default=0)
    parser.add_argument("--node-add-min-embedding-similarity", type=float, default=0.5)
    parser.add_argument("--node-add-min-wl-dissimilarity", type=float, default=0.2)
    parser.add_argument("--node-add-negative-margin", type=float, default=0.2)
    parser.add_argument("--node-add-temperature", type=float, default=0.1)
    parser.add_argument(
        "--node-add-validation-gradient-alignment",
        action="store_true",
        help="Filter structurally selected node-addition negatives by validation-gradient cosine.",
    )
    parser.add_argument("--node-add-validation-gradient-threshold", type=float, default=0.0)
    parser.add_argument(
        "--node-add-validation-gradient-scope",
        choices=["encoder", "last_encoder"],
        default="encoder",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=0,
        help="Stop after this many epochs without validation-accuracy improvement; 0 disables it.",
    )
    parser.add_argument("--early-stopping-min-epochs", type=int, default=0)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    parser.add_argument("--save-learning-curves", action="store_true")
    parser.add_argument("--affinity-hidden-dim", type=int, default=32)
    parser.add_argument("--affinity-dropout", type=float, default=0.1)
    parser.add_argument("--affinity-supervision-weight", type=float, default=0.1)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cuda-devices", nargs="*", default=[])
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args(argv)
    args.datasets = [dataset.upper() for dataset in args.datasets]
    args.models = [item.lower() for item in args.models]
    args.fusions = [item.lower() for item in args.fusions]
    args.negative_schemes = [item.lower() for item in args.negative_schemes]
    if not args.run_name:
        args.run_name = time.strftime("context_aware_gnn_search_%Y%m%d_%H%M%S")
    unknown_fusions = sorted(set(args.fusions) - set(DEFAULT_FUSIONS) - set(EXPERIMENTAL_FUSIONS))
    if unknown_fusions:
        raise ValueError(f"unknown fusions: {unknown_fusions}; available={DEFAULT_FUSIONS + EXPERIMENTAL_FUSIONS}")
    return args


def main() -> None:
    args = parse_args()
    if args.worker or args.jobs <= 1:
        run_sequential(args)
    else:
        run_parallel(args)


if __name__ == "__main__":
    main()
