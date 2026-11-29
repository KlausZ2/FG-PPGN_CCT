from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def expected_calibration_error(
    labels: np.ndarray, probabilities: np.ndarray, bins: int = 15
) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    assignments = np.clip(np.digitize(probabilities, edges) - 1, 0, bins - 1)
    error = 0.0
    for bin_id in range(bins):
        mask = assignments == bin_id
        if not np.any(mask):
            continue
        accuracy = labels[mask].mean()
        confidence = probabilities[mask].mean()
        error += mask.mean() * abs(float(accuracy - confidence))
    return float(error)


def best_f1_threshold(labels: np.ndarray, probabilities: np.ndarray) -> float:
    candidates = np.unique(
        np.concatenate((np.linspace(0.05, 0.95, 181), probabilities))
    )
    # Evaluating every unique score is expensive for large arrays. Quantiles
    # preserve the exact useful range while bounding work deterministically.
    if candidates.size > 2000:
        candidates = np.quantile(candidates, np.linspace(0.0, 1.0, 2000))
    scores = [f1_score(labels, probabilities >= threshold) for threshold in candidates]
    return float(candidates[int(np.argmax(scores))])


def classification_metrics(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5
) -> Dict[str, float | int | list]:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities >= threshold).astype(np.int64)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    specificity = tn / max(tn + fp, 1)
    metrics = {
        "n": int(labels.size),
        "positive_rate": float(labels.mean()),
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "brier": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "ece_15bin": expected_calibration_error(labels, probabilities, bins=15),
        "confusion_matrix": matrix.tolist(),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return metrics


def best_f1_thresholds(
    labels: np.ndarray, probabilities: np.ndarray
) -> float | list[float]:
    """Select one validation-only F1 threshold per binary task.

    Missing labels are represented by NaN. Tasks without both classes in the
    validation split fall back to 0.5 rather than leaking information from the
    test split.
    """

    labels_array = np.asarray(labels, dtype=np.float64)
    probabilities_array = np.asarray(probabilities, dtype=np.float64)
    single_task = labels_array.ndim == 1
    if single_task:
        labels_array = labels_array[:, None]
        probabilities_array = probabilities_array[:, None]
    if labels_array.shape != probabilities_array.shape or labels_array.ndim != 2:
        raise ValueError(
            f"Expected matching [N] or [N,T] arrays, got "
            f"{labels_array.shape} and {probabilities_array.shape}"
        )
    thresholds: list[float] = []
    for task_index in range(labels_array.shape[1]):
        mask = np.isfinite(labels_array[:, task_index]) & np.isfinite(
            probabilities_array[:, task_index]
        )
        task_labels = labels_array[mask, task_index].astype(np.int64)
        task_probabilities = probabilities_array[mask, task_index]
        if task_labels.size == 0 or np.unique(task_labels).size < 2:
            thresholds.append(0.5)
        else:
            thresholds.append(best_f1_threshold(task_labels, task_probabilities))
    return thresholds[0] if single_task else thresholds


def multitask_classification_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float | Sequence[float] = 0.5,
    task_names: Sequence[str] | None = None,
) -> Dict[str, Any]:
    """Compute MoleculeNet-style macro metrics with missing-label masking.

    ROC-AUC and PR-AUC are computed per task and macro-averaged over tasks that
    contain both classes in the evaluated split. Other thresholded metrics are
    macro-averaged over tasks with at least one observed label. The aggregate
    confusion matrix is additionally retained for diagnostic plots.
    """

    labels_array = np.asarray(labels, dtype=np.float64)
    probabilities_array = np.asarray(probabilities, dtype=np.float64)
    single_task = labels_array.ndim == 1
    if single_task:
        labels_array = labels_array[:, None]
        probabilities_array = probabilities_array[:, None]
    if labels_array.shape != probabilities_array.shape or labels_array.ndim != 2:
        raise ValueError(
            f"Expected matching [N] or [N,T] arrays, got "
            f"{labels_array.shape} and {probabilities_array.shape}"
        )
    num_tasks = labels_array.shape[1]
    names = list(task_names or [f"task_{index}" for index in range(num_tasks)])
    if len(names) != num_tasks:
        raise ValueError(f"Expected {num_tasks} task names, got {len(names)}")
    threshold_array = np.asarray(threshold, dtype=np.float64)
    if threshold_array.ndim == 0:
        threshold_array = np.full(num_tasks, float(threshold_array))
    if threshold_array.shape != (num_tasks,):
        raise ValueError(
            f"Expected one threshold per task ({num_tasks}), got {threshold_array.shape}"
        )

    task_metrics: list[Dict[str, Any]] = []
    total_matrix = np.zeros((2, 2), dtype=np.int64)
    observed_labels: list[np.ndarray] = []
    macro_keys = (
        "roc_auc",
        "pr_auc",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "mcc",
        "brier",
        "log_loss",
        "ece_15bin",
    )
    for task_index, task_name in enumerate(names):
        mask = np.isfinite(labels_array[:, task_index]) & np.isfinite(
            probabilities_array[:, task_index]
        )
        task_labels = labels_array[mask, task_index].astype(np.int64)
        task_probabilities = probabilities_array[mask, task_index]
        task_threshold = float(threshold_array[task_index])
        if task_labels.size == 0:
            task_metrics.append(
                {
                    "task_index": task_index,
                    "task": task_name,
                    "n": 0,
                    "positive_rate": None,
                    "threshold": task_threshold,
                    **{key: None for key in macro_keys},
                    "confusion_matrix": [[0, 0], [0, 0]],
                    "tn": 0,
                    "fp": 0,
                    "fn": 0,
                    "tp": 0,
                }
            )
            continue

        observed_labels.append(task_labels)
        predictions = (task_probabilities >= task_threshold).astype(np.int64)
        matrix = confusion_matrix(task_labels, predictions, labels=[0, 1])
        total_matrix += matrix
        tn, fp, fn, tp = matrix.ravel()
        has_both_classes = np.unique(task_labels).size == 2
        specificity = tn / max(tn + fp, 1)
        task_metrics.append(
            {
                "task_index": task_index,
                "task": task_name,
                "n": int(task_labels.size),
                "positive_rate": float(task_labels.mean()),
                "threshold": task_threshold,
                "roc_auc": float(roc_auc_score(task_labels, task_probabilities))
                if has_both_classes
                else None,
                "pr_auc": float(average_precision_score(task_labels, task_probabilities))
                if has_both_classes
                else None,
                "accuracy": float(accuracy_score(task_labels, predictions)),
                "balanced_accuracy": float(
                    balanced_accuracy_score(task_labels, predictions)
                ),
                "precision": float(
                    precision_score(task_labels, predictions, zero_division=0)
                ),
                "recall": float(recall_score(task_labels, predictions, zero_division=0)),
                "specificity": float(specificity),
                "f1": float(f1_score(task_labels, predictions, zero_division=0)),
                "mcc": float(matthews_corrcoef(task_labels, predictions)),
                "brier": float(brier_score_loss(task_labels, task_probabilities)),
                "log_loss": float(
                    log_loss(task_labels, task_probabilities, labels=[0, 1])
                ),
                "ece_15bin": expected_calibration_error(
                    task_labels, task_probabilities, bins=15
                ),
                "confusion_matrix": matrix.tolist(),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )

    def macro_mean(key: str) -> float:
        values = [
            float(item[key])
            for item in task_metrics
            if item.get(key) is not None and np.isfinite(float(item[key]))
        ]
        return float(np.mean(values)) if values else float("nan")

    flat_labels = (
        np.concatenate(observed_labels) if observed_labels else np.empty(0, dtype=np.int64)
    )
    tn, fp, fn, tp = total_matrix.ravel()
    metrics: Dict[str, Any] = {
        "n": int(flat_labels.size),
        "num_molecules": int(labels_array.shape[0]),
        "num_tasks": int(num_tasks),
        "valid_roc_auc_tasks": int(
            sum(item.get("roc_auc") is not None for item in task_metrics)
        ),
        "positive_rate": float(flat_labels.mean()) if flat_labels.size else None,
        "threshold": float(threshold_array[0])
        if single_task
        else threshold_array.tolist(),
        **{key: macro_mean(key) for key in macro_keys},
        "confusion_matrix": total_matrix.tolist(),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "task_metrics": task_metrics,
    }
    return metrics


def bootstrap_interval(
    labels: np.ndarray,
    probabilities: np.ndarray,
    metric: str,
    samples: int = 500,
    seed: int = 42,
) -> Tuple[float, float]:
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        indices = rng.integers(0, len(labels), size=len(labels))
        sampled_labels = labels[indices]
        if np.unique(sampled_labels).size < 2:
            continue
        sampled_probabilities = probabilities[indices]
        if metric == "roc_auc":
            value = roc_auc_score(sampled_labels, sampled_probabilities)
        elif metric == "pr_auc":
            value = average_precision_score(sampled_labels, sampled_probabilities)
        else:
            raise ValueError(metric)
        values.append(value)
    lower, upper = np.quantile(values, (0.025, 0.975))
    return float(lower), float(upper)
