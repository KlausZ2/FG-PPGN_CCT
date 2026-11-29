from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = PROJECT_ROOT / "baseline_comparison" / "artifacts"
RUN_ROOT = ARTIFACT_ROOT / "runs"
DATASETS = ("bace", "bbbp", "tox21", "clintox", "hiv", "sider")
MODELS = ("dmpnn", "gin_scratch", "attrmasking", "mgssl", "molclr_scratch", "molclr")
SEEDS = (42, 43, 44)
PRETRAINED = {"attrmasking", "mgssl", "molclr"}


def macro_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    if labels.ndim == 1:
        labels = labels[:, None]
    if scores.ndim == 1:
        scores = scores[:, None]
    values = []
    for task in range(labels.shape[1]):
        valid = np.isfinite(labels[:, task])
        y = labels[valid, task]
        if len(y) and np.unique(y).size == 2:
            values.append(roc_auc_score(y, scores[valid, task]))
    return float(np.mean(values))


def same_labels(left: np.ndarray, right: np.ndarray) -> bool:
    left = np.asarray(left)
    right = np.asarray(right)
    if left.ndim == 1:
        left = left[:, None]
    if right.ndim == 1:
        right = right[:, None]
    return left.shape == right.shape and np.array_equal(
        np.nan_to_num(left, nan=-19), np.nan_to_num(right, nan=-19)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the frozen baseline evidence package.")
    parser.add_argument(
        "--allow-missing-checkpoints",
        action="store_true",
        help=(
            "audit metrics, predictions, histories, and initialization metadata "
            "without requiring regenerated per-run best.pt files"
        ),
    )
    args = parser.parse_args()

    errors = []
    audited_runs = 0
    split_audit = {}
    for dataset in DATASETS:
        data_root = PROJECT_ROOT / "data" / "processed" / "downstream" / dataset
        labels_all = np.load(data_root / "labels.npy")
        split_all = np.load(data_root / "split.npy")
        records = pd.read_csv(data_root / "records.csv")
        eligible = np.load(ARTIFACT_ROOT / "prepared" / dataset / "eligible.npy")
        expected_test = np.flatnonzero((split_all == 2) & eligible)

        scaffold_sets = []
        for split_id in range(3):
            values = records.loc[(split_all == split_id) & eligible, "scaffold"].fillna("").astype(str)
            scaffold_sets.append(set(values))
        overlaps = {
            "train_valid": len(scaffold_sets[0] & scaffold_sets[1]),
            "train_test": len(scaffold_sets[0] & scaffold_sets[2]),
            "valid_test": len(scaffold_sets[1] & scaffold_sets[2]),
        }
        split_audit[dataset] = {
            "eligible": int(eligible.sum()),
            "test_count": int(len(expected_test)),
            "scaffold_overlaps": overlaps,
        }
        if any(overlaps.values()):
            errors.append(f"{dataset}: scaffold overlap {overlaps}")

        for model in MODELS:
            for seed in SEEDS:
                run_dir = RUN_ROOT / dataset / model / f"seed_{seed}"
                metric_path = run_dir / "metrics.json"
                prediction_path = run_dir / "test_predictions.npz"
                if not metric_path.exists() or not prediction_path.exists():
                    errors.append(f"missing completed run: {dataset}/{model}/seed_{seed}")
                    continue
                audited_runs += 1
                metrics = json.loads(metric_path.read_text(encoding="utf-8"))
                prediction = np.load(prediction_path)
                indices = prediction["indices"].astype(np.int64)
                order = np.argsort(indices)
                indices = indices[order]
                pred_labels = prediction["labels"][order]
                pred_scores = prediction["scores"][order]
                if not np.array_equal(indices, expected_test):
                    errors.append(f"{dataset}/{model}/{seed}: test indices mismatch")
                if not same_labels(pred_labels, labels_all[indices]):
                    errors.append(f"{dataset}/{model}/{seed}: labels mismatch")
                recomputed = macro_auc(pred_labels, pred_scores)
                if not np.isclose(recomputed, metrics["test_roc_auc"], atol=1e-9):
                    errors.append(
                        f"{dataset}/{model}/{seed}: AUC mismatch "
                        f"{recomputed} != {metrics['test_roc_auc']}"
                    )
                if metrics.get("max_atoms") != 100:
                    errors.append(f"{dataset}/{model}/{seed}: max_atoms audit failed")

                initialization = metrics.get("initialization", {})
                if model in PRETRAINED:
                    if not initialization.get("pretrained"):
                        errors.append(f"{dataset}/{model}/{seed}: not marked pretrained")
                    if initialization.get("loaded_tensor_count", 0) <= 0:
                        errors.append(f"{dataset}/{model}/{seed}: no checkpoint tensors loaded")
                    if not initialization.get("checkpoint_sha256"):
                        errors.append(f"{dataset}/{model}/{seed}: no checkpoint checksum")
                elif initialization.get("pretrained"):
                    errors.append(f"{dataset}/{model}/{seed}: scratch model marked pretrained")

                if model != "dmpnn":
                    history_path = run_dir / "history.csv"
                    checkpoint_path = run_dir / "best.pt"
                    if not history_path.exists():
                        errors.append(f"{dataset}/{model}/{seed}: missing history")
                    else:
                        history = pd.read_csv(history_path)
                        if any("test" in column.lower() for column in history.columns):
                            errors.append(f"{dataset}/{model}/{seed}: test metric in training history")
                        selected = history.loc[history.valid_roc_auc.idxmax()]
                        if int(selected.epoch) != int(metrics["best_epoch"]):
                            errors.append(f"{dataset}/{model}/{seed}: best epoch mismatch")
                    if not checkpoint_path.exists() and not args.allow_missing_checkpoints:
                        errors.append(f"{dataset}/{model}/{seed}: missing checkpoint")

    ours = pd.read_csv(ARTIFACT_ROOT / "ours_explore2_filtered" / "per_seed.csv")
    if len(ours) != len(DATASETS) * len(SEEDS):
        errors.append("Explore 2 filtered extraction does not contain 18 rows")
    if ours[["dataset", "seed"]].duplicated().any():
        errors.append("Explore 2 filtered extraction has duplicate dataset/seed rows")

    result = {
        "passed": not errors,
        "audited_run_count": audited_runs,
        "expected_run_count": len(DATASETS) * len(MODELS) * len(SEEDS),
        "checkpoint_files_required": not args.allow_missing_checkpoints,
        "explore2_row_count": int(len(ours)),
        "split_audit": split_audit,
        "errors": errors,
    }
    output = ARTIFACT_ROOT / "summary" / "validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
