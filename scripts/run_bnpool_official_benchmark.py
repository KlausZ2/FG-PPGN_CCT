#!/usr/bin/env python3
"""Run BN-Pool on a TU dataset with the official training pipeline."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = ROOT / "external" / "benchmarks" / "BN-Pool"
OFFICIAL_COMMIT = "206bcb4c642468ba4c51f79812ff1e220756937f"
CONFIG_BY_DATASET = {
    "MUTAG": "mutag",
    "ENZYMES": "enzymes",
    "IMDB-BINARY": "imdb-b",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=300)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo = args.repo.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / f"{args.dataset}.json"

    repo_python = repo / ".venv" / "bin" / "python"
    nvjitlink = (
        repo / ".venv" / "lib" / "python3.12" / "site-packages" /
        "nvidia" / "nvjitlink" / "lib"
    )
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "LD_LIBRARY_PATH": str(nvjitlink),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })

    dataset_config = CONFIG_BY_DATASET.get(args.dataset, "mutag")
    generic_dataset = args.dataset not in CONFIG_BY_DATASET
    fold_results: list[dict[str, float | int]] = []
    started = time.time()

    for fold in range(args.folds):
        fold_dir = output_dir / "hydra" / args.dataset / f"fold_{fold}"
        command = [
            str(repo_python),
            "run_classification.py",
            f"dataset={dataset_config}",
            "pooler=bnpool",
            "logger=none",
            f"dataset.hparams.fold_id={fold}",
            f"epochs={args.epochs}",
            f"callbacks.patience={args.patience}",
            "callbacks.early_stop=true",
            "callbacks.checkpoints=true",
            "callbacks.params_scheduling.epochs=300",
            f"hydra.run.dir={fold_dir}",
        ]
        if generic_dataset:
            command.append(f"dataset.name={args.dataset}")

        fold_started = time.time()
        completed = subprocess.run(
            command,
            cwd=repo,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        log_path = output_dir / f"{args.dataset}_fold_{fold}.log"
        log_path.write_text(completed.stdout)
        match = re.search(
            rf"BNPOOL_RESULT dataset={re.escape(args.dataset)} "
            rf"fold={fold} test_acc=([0-9.]+)",
            completed.stdout,
        )
        if completed.returncode != 0 or match is None:
            print(completed.stdout[-4000:], flush=True)
            raise RuntimeError(
                f"BN-Pool failed for {args.dataset} fold {fold}; see {log_path}"
            )

        accuracy = float(match.group(1))
        fold_results.append({
            "fold": fold,
            "accuracy": accuracy,
            "seconds": time.time() - fold_started,
        })
        accuracies = np.asarray([row["accuracy"] for row in fold_results])
        payload = {
            "dataset": args.dataset,
            "method": "BN-Pool",
            "venue": "TMLR 2026",
            "official_repo": (
                "https://github.com/NGMLGroup/"
                "Bayesian-Nonparametric-Graph-Pooling"
            ),
            "official_commit": OFFICIAL_COMMIT,
            "protocol": {
                "folds": args.folds,
                "split_seed": 777,
                "max_epochs": args.epochs,
                "early_stopping_patience": args.patience,
                "eta_schedule_epochs": 300,
                "dataset_config": dataset_config,
                "generic_dataset_name_override": generic_dataset,
                "architecture": "official classification architecture",
                "pooler": "official BN-Pool defaults",
                "checkpoint_selection": "best validation checkpoint per fold",
                "deviation": "population std across held-out test folds",
            },
            "completed_folds": len(fold_results),
            "mean_accuracy": float(accuracies.mean()),
            "population_std": float(accuracies.std(ddof=0)),
            "elapsed_seconds": time.time() - started,
            "fold_results": fold_results,
        }
        result_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(
            f"{args.dataset} fold={fold} accuracy={accuracy:.6f} "
            f"running={payload['mean_accuracy']:.6f}"
            f"+/-{payload['population_std']:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
