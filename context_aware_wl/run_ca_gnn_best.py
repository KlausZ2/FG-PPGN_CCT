#!/usr/bin/env python3
"""Run the selected CA-GNN pair profile with generative negative augmentation."""
from __future__ import annotations

import sys

from run_context_aware_gnn_search import ROOT, parse_args, run_parallel, run_sequential


def profile_args(pair_mode: str = "auto", argv: list[str] | None = None):
    if pair_mode not in {"auto", "ordered", "unordered"}:
        raise ValueError(f"unknown pair profile: {pair_mode}")
    profile = "ca_gnn_current.csv" if pair_mode == "auto" else f"ca_gnn_{pair_mode}.csv"
    defaults = [
        "--use-best-gnn-configs", "--models", "auto",
        "--best-gnn-config-csv", str(ROOT / "configs" / profile),
        "--wl2-pair-mode", pair_mode,
        "--negative-schemes", "contextual_infonce_lcb_sparse_consistent", "node_addition_hard_negative",
        "--per-dataset-negative-config", str(ROOT / "configs/ca_gnn_genaug_negative.json"),
        "--seed", "20260712", "--epochs", "50", "--cv-folds", "5", "--cv-protocol", "nested",
        "--node-add-edge-ratio", "0.20", "--node-add-candidates", "4",
        "--node-add-hard-negative-weight", "0.05", "--node-add-class-label-bias", "0.8",
        "--node-add-informative-threshold", "0.05", "--node-add-wl-iterations", "3",
        "--node-add-wl2-iterations", "1", "--node-add-max-wl-candidates-per-anchor", "1",
        "--node-add-min-embedding-similarity", "0.8", "--node-add-min-wl-dissimilarity", "0.5",
        "--node-add-negative-margin", "0.2", "--node-add-temperature", "0.1",
        "--node-add-validation-gradient-alignment", "--node-add-validation-gradient-threshold", "-0.10",
        "--node-add-validation-gradient-scope", "encoder", "--save-learning-curves",
    ]
    args = parse_args(defaults + (sys.argv[1:] if argv is None else argv))
    if pair_mode != "auto":
        if args.wl2_pair_mode not in {pair_mode, "auto"}:
            raise ValueError(f"The {pair_mode} entry point cannot run {args.wl2_pair_mode} pairs")
        args.wl2_pair_mode = pair_mode
    return args


def run_profile(pair_mode: str = "auto") -> None:
    args = profile_args(pair_mode)
    if args.worker or args.jobs <= 1:
        run_sequential(args)
    else:
        run_parallel(args)


if __name__ == "__main__":
    run_profile()
