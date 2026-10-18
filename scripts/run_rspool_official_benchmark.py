#!/usr/bin/env python3
"""Run clean RS-Pool graph-classification evaluation with the official code.

This wrapper intentionally imports the model, data loader, trainer, and evaluator
from king/rs-pool.  It only adds the missing multi-fold orchestration and durable
result logging; no RS-Pool architecture or optimization code is reimplemented.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = ROOT / "external" / "benchmarks" / "RS-Pool"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=101)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--value-alpha", type=float, default=20.0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-fold", type=int, default=0)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo = args.repo.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # The official loader resolves datasets and split files relative to cwd.
    os.chdir(repo)
    sys.path.insert(0, str(repo))

    from datasets.loader import data_loader  # noqa: PLC0415
    from src.models.gcn import GCN  # noqa: PLC0415
    from src.models.utils import (  # noqa: PLC0415
        normalize_tensor_adj,
        test_function,
        train_function,
    )
    from src.utils import set_seed  # noqa: PLC0415

    # This also makes an official-loader split deterministic when a dataset has
    # no split JSON in the repository (currently PTC_MR in our seven datasets).
    set_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    data = data_loader(args.dataset)
    # The official trainer recomputes this deterministic transform for every
    # graph at every epoch.  Cache the exact official transform once, then use
    # its existing ``normalize=False`` path to avoid redundant CPU work.
    data.Adj_list = [normalize_tensor_adj(adj) for adj in data.Adj_list]
    device = torch.device(args.device)
    fold_results: list[dict[str, float | int]] = []
    started = time.time()

    stop_fold = min(args.start_fold + args.folds, len(data.split))
    for fold in range(args.start_fold, stop_fold):
        fold_started = time.time()
        fold_seed = args.seed + fold
        set_seed(fold_seed)

        model = GCN(
            data.input_dim,
            args.hidden_dim,
            data.num_classes,
            device,
            pooling="rs-pool",
            value_alpha=args.value_alpha,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        model = train_function(
            model,
            optimizer,
            data,
            fold,
            device,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            verbose=False,
            normalize=False,
        )
        *_, adj_test, x_test, y_test = data.get_fold_data(fold)
        accuracy = test_function(
            model,
            data,
            adj_test,
            x_test,
            y_test,
            device,
            batch_size=args.batch_size,
            verbose=False,
            normalize=False,
        )
        fold_result = {
            "fold": fold,
            "seed": fold_seed,
            "accuracy": float(accuracy),
            "seconds": time.time() - fold_started,
        }
        fold_results.append(fold_result)

        accuracies = np.asarray([row["accuracy"] for row in fold_results])
        payload = {
            "dataset": args.dataset,
            "method": "RS-Pool",
            "backbone": "official dense 2-layer GCN",
            "official_repo": "https://github.com/king/rs-pool",
            "official_commit": "07770440cfb0dfa84084daef24c410d6c28ccc66",
            "protocol": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "hidden_dim": args.hidden_dim,
                "value_alpha": args.value_alpha,
                "learning_rate": args.learning_rate,
                "base_seed": args.seed,
                "cpu_threads": args.cpu_threads,
                "adjacency_normalization": "official transform, precomputed once",
                "split_source": (
                    "official repository JSON"
                    if (repo / "data_splits" / f"{args.dataset}_splits.json").exists()
                    and args.dataset != "PTC_MR"
                    else "official loader deterministic generated split"
                ),
            },
            "completed_folds": len(fold_results),
            "requested_fold_range": [args.start_fold, stop_fold],
            "mean_accuracy": float(accuracies.mean()),
            "population_std": float(accuracies.std(ddof=0)),
            "elapsed_seconds": time.time() - started,
            "fold_results": fold_results,
        }
        result_path = output_dir / f"{args.dataset}.json"
        result_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(
            f"{args.dataset} fold={fold} accuracy={float(accuracy):.6f} "
            f"running={payload['mean_accuracy']:.6f}+/-{payload['population_std']:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
