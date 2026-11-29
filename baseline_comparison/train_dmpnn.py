from __future__ import annotations

import argparse
import json
import os
import runpy
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREPARED_ROOT = PROJECT_ROOT / "baseline_comparison" / "artifacts" / "prepared"
RUN_ROOT = PROJECT_ROOT / "baseline_comparison" / "artifacts" / "runs"
CHEMPROP_ROOT = PROJECT_ROOT / "baseline_comparison" / "vendor" / "chemprop-v1"
CHEMPROP_DEPS = Path("/tmp/wl_baseline_deps")


def macro_auc(labels: np.ndarray, scores: np.ndarray):
    if labels.ndim == 1:
        labels = labels[:, None]
    if scores.ndim == 1:
        scores = scores[:, None]
    per_task = []
    for task in range(labels.shape[1]):
        valid = np.isfinite(labels[:, task])
        y = labels[valid, task]
        if len(y) == 0 or np.unique(y).size < 2:
            per_task.append(None)
        else:
            per_task.append(float(roc_auc_score(y, scores[valid, task])))
    finite = [value for value in per_task if value is not None]
    return float(np.mean(finite)), per_task


def run(args: argparse.Namespace) -> Path:
    prepared = PREPARED_ROOT / args.dataset
    manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    tasks = manifest["task_names"]
    output = RUN_ROOT / args.dataset / "dmpnn" / f"seed_{args.seed}"
    metrics_path = output / "metrics.json"
    if metrics_path.exists() and not args.force:
        print(f"SKIP {metrics_path}")
        return metrics_path
    if output.exists() and args.force:
        shutil.rmtree(output)
    chemprop_output = output / "chemprop"
    chemprop_output.mkdir(parents=True, exist_ok=True)

    original_argv = sys.argv[:]
    original_path = sys.path[:]
    original_torch_load = torch.load
    started = time.time()
    try:
        sys.path.insert(0, str(CHEMPROP_ROOT))
        # Append so the system NumPy/Pandas/Torch remain authoritative; only
        # Chemprop's missing lightweight dependencies are resolved here.
        if str(CHEMPROP_DEPS) not in sys.path:
            sys.path.append(str(CHEMPROP_DEPS))
        sys.argv = [
            str(CHEMPROP_ROOT / "train.py"),
            "--data_path",
            str(prepared / "train.csv"),
            "--separate_val_path",
            str(prepared / "valid.csv"),
            "--separate_test_path",
            str(prepared / "test.csv"),
            "--dataset_type",
            "classification",
            "--save_dir",
            str(chemprop_output),
            "--seed",
            str(args.seed),
            "--pytorch_seed",
            str(args.seed),
            "--gpu",
            str(args.gpu),
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--num_workers",
            str(args.workers),
            "--metric",
            "auc",
            "--hidden_size",
            "300",
            "--depth",
            "3",
            "--ffn_num_layers",
            "2",
            "--dropout",
            "0.0",
            "--grad_clip",
            "5.0",
            "--ignore_nan_metrics",
            "--save_preds",
            "--save_smiles_splits",
            "--quiet",
        ]
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/wl_baseline_matplotlib")
        # Chemprop v1 checkpoints contain an argparse.Namespace. PyTorch 2.6+
        # changed torch.load's default to weights_only=True, so retain the
        # trusted official v1 behavior without editing vendored source.
        def chemprop_compatible_load(*load_args, **load_kwargs):
            load_kwargs.setdefault("weights_only", False)
            return original_torch_load(*load_args, **load_kwargs)

        torch.load = chemprop_compatible_load
        runpy.run_path(str(CHEMPROP_ROOT / "train.py"), run_name="__main__")
    finally:
        torch.load = original_torch_load
        sys.argv = original_argv
        sys.path[:] = original_path

    test_frame = pd.read_csv(prepared / "test.csv")
    pred_frame = pd.read_csv(chemprop_output / "test_preds.csv")
    if len(test_frame) != len(pred_frame):
        raise RuntimeError("Chemprop prediction length mismatch")
    labels = test_frame[tasks].to_numpy(dtype=np.float32)
    scores = pred_frame[tasks].to_numpy(dtype=np.float32)
    test_auc, per_task = macro_auc(labels, scores)
    indices = np.load(prepared / "test_indices.npy")
    np.savez_compressed(
        output / "test_predictions.npz",
        indices=indices,
        labels=labels,
        scores=scores,
    )
    metrics = {
        "dataset": args.dataset,
        "model": "dmpnn",
        "seed": args.seed,
        "test_roc_auc": test_auc,
        "test_per_task_roc_auc": per_task,
        "split_counts": manifest["split_counts"],
        "max_atoms": 100,
        "initialization": {
            "pretrained": False,
            "mode": "scratch",
            "implementation": "official Chemprop v1.7.0",
            "official_commit": "97c03cb658be4081bbc4e8655e6670eff80d26a4",
        },
        "selection_rule": "best validation ROC-AUC checkpoint; test evaluated once",
        "training_seconds": time.time() - started,
        "args": vars(args),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, sort_keys=True), flush=True)
    return metrics_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--gpu", default=0, type=int)
    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
