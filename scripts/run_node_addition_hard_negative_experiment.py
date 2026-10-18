#!/usr/bin/env python3
"""Run one paired-protocol node-addition hard-negative experiment condition.

This thin driver reuses the repository's current CA-GNN configuration and its
fixed five-fold nested protocol.  Invoke it once for the baseline and once per
edge ratio; independent invocations can safely be assigned to separate GPUs.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
CONTEXT_DIR = ROOT / "context_aware_wl"
REFERENCE_ARGS = (
    CONTEXT_DIR
    / "runs"
    / "ca_gnn_small3_current_paired_baseline_50ep5fold_20260822"
    / "run_args.json"
)
DEFAULT_EPOCHS = {
    "MUTAG": 50,
    "PTC_MR": 60,
    "BZR": 50,
    "ENZYMES": 50,
    "IMDB-BINARY": 50,
    "COX2": 50,
    "PROTEINS": 20,
    "NCI1": 50,
}

import sys

sys.path.insert(0, str(CONTEXT_DIR))

from run_context_aware_gnn_search import parse_args as parse_context_args  # noqa: E402
from run_context_aware_gnn_search import run_sequential  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DEFAULT_EPOCHS), required=True)
    parser.add_argument(
        "--edge-ratio",
        type=float,
        default=None,
        help="Added node-incident undirected edges / original undirected edges. Omit for baseline.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--cv-folds", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--weight", type=float, default=0.05)
    parser.add_argument(
        "--node-add-mode",
        choices=["self", "cross_class", "combined"],
        default="self",
        help="Generate from the anchor, from its closest eligible other-class graph, or both.",
    )
    parser.add_argument("--cross-class-weight", type=float, default=0.05)
    parser.add_argument("--min-target-wl-similarity", type=float, default=0.4)
    parser.add_argument("--min-target-wl-advantage", type=float, default=0.0)
    parser.add_argument("--class-label-bias", type=float, default=0.8)
    parser.add_argument("--informative-threshold", type=float, default=0.05)
    parser.add_argument("--wl-iterations", type=int, default=3)
    parser.add_argument("--wl2-iterations", type=int, default=1)
    parser.add_argument("--wl2-pair-mode", choices=["ordered", "unordered"], default="ordered")
    parser.add_argument("--max-wl-candidates-per-anchor", type=int, default=0)
    parser.add_argument("--max-wl-anchors-per-batch", type=int, default=0)
    parser.add_argument("--min-embedding-similarity", type=float, default=0.5)
    parser.add_argument("--min-wl-dissimilarity", type=float, default=0.2)
    parser.add_argument("--negative-margin", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument(
        "--validation-gradient-threshold",
        type=float,
        default=None,
        help="Enable the second-stage validation-gradient gate at this cosine threshold.",
    )
    parser.add_argument(
        "--validation-gradient-scope",
        choices=["encoder", "last_encoder"],
        default="encoder",
    )
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--reference-args", type=Path, default=REFERENCE_ARGS)
    parser.add_argument("--runs-dir", type=Path, default=CONTEXT_DIR / "runs")
    parser.add_argument("--no-cuda", action="store_true")
    return parser.parse_args()


def build_run_args(options: argparse.Namespace) -> SimpleNamespace:
    # Historical snapshots predate some runner options. Start from today's
    # parser defaults so replay remains forward-compatible, then apply the
    # saved experiment arguments and explicit command-line overrides.
    payload = vars(parse_context_args([]))
    payload.update(json.loads(options.reference_args.read_text(encoding="utf-8")))
    payload["datasets"] = [options.dataset]
    payload["epochs"] = int(options.epochs or DEFAULT_EPOCHS[options.dataset])
    if options.cv_folds is not None:
        payload["cv_folds"] = int(options.cv_folds)
    if options.seed is not None:
        payload["seed"] = int(options.seed)
    payload["runs_dir"] = options.runs_dir.resolve()
    payload["best_gnn_config_csv"] = (ROOT / "configs/ca_gnn_current.csv").resolve()
    payload["per_dataset_negative_config"] = (
        ROOT / "configs/semantic_lcb_sparse_consistent.json"
    ).resolve()
    payload["data_root"] = (ROOT / "data/TUDataset").resolve()
    payload["svm_runs_dir"] = (CONTEXT_DIR / "runs").resolve()
    payload["no_cuda"] = bool(options.no_cuda)
    payload["jobs"] = 1
    payload["save_learning_curves"] = True
    payload.setdefault("early_stopping_patience", 0)
    payload.setdefault("early_stopping_min_epochs", 0)
    payload.setdefault("early_stopping_min_delta", 0.0)
    payload["worker"] = False
    payload["include_baseline"] = False

    condition = (
        "baseline"
        if options.edge_ratio is None
        else f"{options.node_add_mode}_edge{int(round(options.edge_ratio * 100)):02d}"
    )
    payload["run_name"] = options.run_name or (
        f"node_add_hard_negative_{options.dataset.lower()}_{condition}_seed{payload['seed']}"
    )
    payload["negative_schemes"] = ["contextual_infonce_lcb_sparse_consistent"]
    if options.edge_ratio is not None:
        if options.node_add_mode in {"self", "combined"}:
            payload["negative_schemes"].append("node_addition_hard_negative")
        if options.node_add_mode in {"cross_class", "combined"}:
            payload["negative_schemes"].append(
                "cross_class_node_addition_hard_negative"
            )
    payload.update(
        {
            "node_add_hard_negative_weight": float(options.weight),
            "cross_class_node_add_hard_negative_weight": float(
                options.cross_class_weight
            ),
            "cross_class_node_add_min_target_wl_similarity": float(
                options.min_target_wl_similarity
            ),
            "cross_class_node_add_min_wl_advantage": float(
                options.min_target_wl_advantage
            ),
            "node_add_candidates": int(options.candidates),
            "node_add_edge_ratio": float(options.edge_ratio or 0.0),
            "node_add_class_label_bias": float(options.class_label_bias),
            "node_add_informative_threshold": float(options.informative_threshold),
            "node_add_wl_iterations": int(options.wl_iterations),
            "node_add_wl2_iterations": int(options.wl2_iterations),
            "wl2_pair_mode": str(options.wl2_pair_mode),
            "node_add_max_wl_candidates_per_anchor": int(
                options.max_wl_candidates_per_anchor
            ),
            "node_add_max_wl_anchors_per_batch": int(
                options.max_wl_anchors_per_batch
            ),
            "node_add_min_embedding_similarity": float(options.min_embedding_similarity),
            "node_add_min_wl_dissimilarity": float(options.min_wl_dissimilarity),
            "node_add_negative_margin": float(options.negative_margin),
            "node_add_temperature": float(options.temperature),
            "node_add_validation_gradient_alignment": (
                options.validation_gradient_threshold is not None
            ),
            "node_add_validation_gradient_threshold": float(
                options.validation_gradient_threshold or 0.0
            ),
            "node_add_validation_gradient_scope": str(options.validation_gradient_scope),
        }
    )
    # Paths loaded from JSON need restoring for code that uses the / operator.
    for key in ("data_root", "runs_dir", "svm_runs_dir", "best_gnn_config_csv", "per_dataset_negative_config"):
        payload[key] = Path(payload[key])
    return SimpleNamespace(**payload)


def main() -> None:
    options = parse_args()
    if options.edge_ratio is not None and options.edge_ratio <= 0.0:
        raise ValueError("--edge-ratio must be positive; omit it for the baseline")
    args = build_run_args(options)
    print(
        f"dataset={options.dataset} condition={args.run_name} epochs={args.epochs} "
        f"device={os.environ.get('CUDA_VISIBLE_DEVICES', 'default')}",
        flush=True,
    )
    run_sequential(args)


if __name__ == "__main__":
    main()
