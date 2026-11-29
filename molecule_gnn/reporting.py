from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from .config import project_path
from .metrics import bootstrap_interval


MODEL_ORDER = ("fg_ppgn", "ppgn", "gin_plus_rwse")
DISPLAY_NAMES = {
    "fg_ppgn": "FG-PPGN (ours)",
    "ppgn": "PPGN",
    "gin_plus_rwse": "GIN+RWSE",
}
COLORS = {
    "fg_ppgn": "#0072B2",
    "ppgn": "#D55E00",
    "gin_plus_rwse": "#009E73",
}


def _load_available(output_root: Path) -> Dict[str, Dict[str, Any]]:
    runs = {}
    for model_name in MODEL_ORDER:
        metrics_path = output_root / model_name / "metrics.json"
        predictions_path = output_root / model_name / "test_predictions.csv"
        history_path = output_root / model_name / "history.csv"
        if not (metrics_path.exists() and predictions_path.exists() and history_path.exists()):
            continue
        runs[model_name] = {
            "metrics": json.loads(metrics_path.read_text(encoding="utf-8")),
            "predictions": pd.read_csv(predictions_path),
            "history": pd.read_csv(history_path),
        }
    return runs


def _performance_rows(runs: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for model_name in MODEL_ORDER:
        if model_name not in runs:
            continue
        run = runs[model_name]
        metrics = run["metrics"]
        test = metrics["test"]
        labels = run["predictions"]["label"].to_numpy()
        probabilities = run["predictions"]["probability"].to_numpy()
        roc_low, roc_high = bootstrap_interval(
            labels, probabilities, "roc_auc", samples=500, seed=42
        )
        pr_low, pr_high = bootstrap_interval(
            labels, probabilities, "pr_auc", samples=500, seed=43
        )
        history = run["history"]
        rows.append(
            {
                "model": model_name,
                "display_name": DISPLAY_NAMES[model_name],
                "parameters": metrics["parameters"]["trainable"],
                "best_epoch": metrics["best_epoch"],
                "threshold": metrics["selected_threshold_from_validation"],
                "roc_auc": test["roc_auc"],
                "roc_auc_ci_low": roc_low,
                "roc_auc_ci_high": roc_high,
                "pr_auc": test["pr_auc"],
                "pr_auc_ci_low": pr_low,
                "pr_auc_ci_high": pr_high,
                "f1": test["f1"],
                "balanced_accuracy": test["balanced_accuracy"],
                "mcc": test["mcc"],
                "accuracy": test["accuracy"],
                "precision": test["precision"],
                "recall": test["recall"],
                "specificity": test["specificity"],
                "brier": test["brier"],
                "ece_15bin": test["ece_15bin"],
                "train_seconds": float(history["train_seconds"].sum()),
                "mean_train_molecules_per_second": float(
                    history["train_molecules_per_second"].mean()
                ),
                "peak_gpu_memory_gib": float(history["gpu_peak_memory_gib"].max()),
            }
        )
    return rows


def _training_curves(runs: Dict[str, Dict[str, Any]], figure_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for model_name, run in runs.items():
        history = run["history"]
        color, label = COLORS[model_name], DISPLAY_NAMES[model_name]
        axes[0].plot(history["epoch"], history["train_loss"], color=color, label=label)
        axes[0].plot(
            history["epoch"], history["valid_loss"], color=color, linestyle="--", alpha=0.8
        )
        axes[1].plot(history["epoch"], history["valid_roc_auc"], color=color, label=label)
        axes[2].plot(history["epoch"], history["valid_pr_auc"], color=color, label=label)
    axes[0].set_title("Loss (solid=train, dashed=validation)")
    axes[1].set_title("Validation ROC-AUC")
    axes[2].set_title("Validation PR-AUC")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Loss")
    axes[1].set_ylabel("ROC-AUC")
    axes[2].set_ylabel("PR-AUC")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figure_dir / "training_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _combined_curves(runs: Dict[str, Dict[str, Any]], figure_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    positive_rate = None
    for model_name, run in runs.items():
        frame = run["predictions"]
        labels = frame["label"].to_numpy()
        probabilities = frame["probability"].to_numpy()
        positive_rate = float(labels.mean())
        fpr, tpr, _ = roc_curve(labels, probabilities)
        precision, recall, _ = precision_recall_curve(labels, probabilities)
        test = run["metrics"]["test"]
        axes[0].plot(
            fpr,
            tpr,
            color=COLORS[model_name],
            label=f"{DISPLAY_NAMES[model_name]} ({test['roc_auc']:.4f})",
        )
        axes[1].plot(
            recall,
            precision,
            color=COLORS[model_name],
            label=f"{DISPLAY_NAMES[model_name]} ({test['pr_auc']:.4f})",
        )
    axes[0].plot((0, 1), (0, 1), "k--", linewidth=1, label="Chance")
    if positive_rate is not None:
        axes[1].axhline(positive_rate, color="black", linestyle="--", linewidth=1, label="Prevalence")
    axes[0].set(title="Test ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="Test precision-recall curves", xlabel="Recall", ylabel="Precision")
    for axis in axes:
        axis.legend(frameon=False)
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "test_roc_pr_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _model_comparison(table: pd.DataFrame, figure_dir: Path) -> None:
    metrics = ["roc_auc", "pr_auc", "f1", "balanced_accuracy", "mcc"]
    long = table.melt(
        id_vars=["display_name"], value_vars=metrics, var_name="metric", value_name="score"
    )
    fig, ax = plt.subplots(figsize=(12, 5.5))
    sns.barplot(data=long, x="metric", y="score", hue="display_name", ax=ax)
    ax.set_ylim(max(0.0, float(long["score"].min()) - 0.08), 1.0)
    ax.set_title("Held-out scaffold test performance")
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.legend(title="", frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _diagnostics(model_name: str, run: Dict[str, Any], figure_dir: Path) -> None:
    frame = run["predictions"]
    labels = frame["label"].to_numpy()
    probabilities = frame["probability"].to_numpy()
    threshold = float(run["metrics"]["selected_threshold_from_validation"])
    predictions = (probabilities >= threshold).astype(int)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    RocCurveDisplay.from_predictions(labels, probabilities, ax=axes[0, 0], color=COLORS[model_name])
    axes[0, 0].plot((0, 1), (0, 1), "k--", linewidth=1)
    axes[0, 0].set_title("ROC")
    PrecisionRecallDisplay.from_predictions(
        labels, probabilities, ax=axes[0, 1], color=COLORS[model_name]
    )
    axes[0, 1].set_title("Precision-recall")

    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    ConfusionMatrixDisplay(matrix, display_labels=["QED < 0.70", "QED >= 0.70"]).plot(
        ax=axes[1, 0], colorbar=False, cmap="Blues", values_format="d"
    )
    axes[1, 0].set_title(f"Confusion matrix (threshold={threshold:.3f})")

    observed, predicted = calibration_curve(labels, probabilities, n_bins=15, strategy="quantile")
    axes[1, 1].plot(predicted, observed, marker="o", color=COLORS[model_name])
    axes[1, 1].plot((0, 1), (0, 1), "k--", linewidth=1)
    axes[1, 1].set(
        title="Reliability diagram", xlabel="Mean predicted probability", ylabel="Observed fraction"
    )
    axes[1, 1].grid(alpha=0.25)
    fig.suptitle(DISPLAY_NAMES[model_name], fontsize=15)
    fig.tight_layout()
    fig.savefig(figure_dir / f"{model_name}_diagnostics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(
        data=frame,
        x="probability",
        hue="label",
        bins=40,
        stat="density",
        common_norm=False,
        element="step",
        fill=False,
        ax=ax,
    )
    ax.axvline(threshold, color="black", linestyle="--", label="Validation-selected threshold")
    ax.set_title(f"{DISPLAY_NAMES[model_name]} score distribution")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figure_dir / f"{model_name}_score_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _markdown_table(table: pd.DataFrame) -> str:
    columns = [
        "display_name",
        "roc_auc",
        "pr_auc",
        "f1",
        "balanced_accuracy",
        "mcc",
        "parameters",
        "best_epoch",
    ]
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = [header, separator]
    for _, row in table[columns].iterrows():
        values = []
        for column in columns:
            value = row[column]
            values.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def build_report(cfg: Dict[str, Any]) -> Path:
    output_root = project_path(cfg, cfg["training"]["output_dir"])
    output_root.mkdir(parents=True, exist_ok=True)
    figure_dir = output_root / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    runs = _load_available(output_root)
    if not runs:
        raise FileNotFoundError(f"No completed model results under {output_root}")
    rows = _performance_rows(runs)
    table = pd.DataFrame(rows)
    table.to_csv(output_root / "performance_results.csv", index=False)
    (output_root / "performance_results.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _training_curves(runs, figure_dir)
    _combined_curves(runs, figure_dir)
    _model_comparison(table, figure_dir)
    for model_name, run in runs.items():
        _diagnostics(model_name, run, figure_dir)

    report = f"""# ZINC-250K 三模型性能结果

任务：QED >= {cfg['dataset']['label_threshold']} 二分类；划分：scaffold-disjoint
{cfg['dataset']['split']}；测试阈值只从验证集选择。ROC-AUC 与 PR-AUC 的区间为
测试集 500 次 bootstrap 的 95% 区间。

{_markdown_table(table)}

详细数值见 `performance_results.csv`；模型权重见各模型目录中的 `best.pt` 与
`last.pt`；逐样本输出见 `test_predictions.csv`；分析图见 `figures/`。
"""
    report_path = output_root / "PERFORMANCE_RESULTS.md"
    report_path.write_text(report, encoding="utf-8")
    print(table.to_string(index=False), flush=True)
    print(f"[report] {report_path}", flush=True)
    return report_path
