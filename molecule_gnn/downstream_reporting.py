from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from .config import project_path
from .downstream import downstream_task_names
from .downstream_training import INITIALIZATIONS, downstream_run_dir


MODEL_ORDER = ("fg_ppgn", "ppgn", "gin_plus_rwse")
INIT_ORDER = ("pretrained", "scratch")
DISPLAY_NAMES = {
    "fg_ppgn": "FG-PPGN",
    "ppgn": "PPGN",
    "gin_plus_rwse": "GIN+RWSE",
}
INIT_NAMES = {"pretrained": "Pretrained", "scratch": "Scratch"}
COLORS = {"fg_ppgn": "#0072B2", "ppgn": "#D55E00", "gin_plus_rwse": "#009E73"}
LINESTYLES = {"pretrained": "-", "scratch": "--"}
METRICS = ("roc_auc", "pr_auc", "f1", "balanced_accuracy", "mcc", "brier")


def _dataset_names(cfg: Dict[str, Any]) -> Tuple[str, ...]:
    return tuple(cfg["datasets"])


def _expected_runs(cfg: Dict[str, Any]) -> Iterable[Tuple[str, str, str, int]]:
    for dataset_name in _dataset_names(cfg):
        for model_name in MODEL_ORDER:
            for initialization in INIT_ORDER:
                for seed in cfg["training"]["seeds"]:
                    yield dataset_name, model_name, initialization, int(seed)


def collect_downstream_runs(
    cfg: Dict[str, Any], require_all: bool = True
) -> Tuple[pd.DataFrame, Dict[Tuple[str, str, str, int], Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    runs: Dict[Tuple[str, str, str, int], Dict[str, Any]] = {}
    missing: List[str] = []
    expected = list(_expected_runs(cfg))
    for dataset_name, model_name, initialization, seed in expected:
        run_dir = downstream_run_dir(
            cfg, dataset_name, model_name, initialization, seed
        )
        paths = {
            "metrics": run_dir / "metrics.json",
            "predictions": run_dir / "test_predictions.csv",
            "history": run_dir / "history.csv",
            "best_checkpoint": run_dir / "best.pt",
        }
        absent = [name for name, path in paths.items() if not path.exists()]
        if absent:
            missing.append(
                f"{dataset_name}/{model_name}/{initialization}/seed_{seed}: {absent}"
            )
            continue
        metrics = json.loads(paths["metrics"].read_text(encoding="utf-8"))
        predictions = pd.read_csv(paths["predictions"])
        history = pd.read_csv(paths["history"])
        key = (dataset_name, model_name, initialization, seed)
        runs[key] = {
            "metrics": metrics,
            "predictions": predictions,
            "history": history,
            "run_dir": run_dir,
        }
        test = metrics["test"]
        threshold = metrics["selected_threshold_from_validation"]
        row = {
            "dataset": dataset_name,
            "dataset_display_name": cfg["datasets"][dataset_name]["display_name"],
            "num_tasks": int(metrics.get("num_tasks", test.get("num_tasks", 1))),
            "model": model_name,
            "model_display_name": DISPLAY_NAMES[model_name],
            "initialization": initialization,
            "initialization_display_name": INIT_NAMES[initialization],
            "seed": seed,
            "best_epoch": metrics["best_epoch"],
            "threshold": threshold
            if isinstance(threshold, (int, float))
            else json.dumps(threshold),
            "parameters": metrics["parameters"]["trainable"],
            "checkpoint": str(paths["best_checkpoint"]),
        }
        row.update({metric: test[metric] for metric in METRICS})
        rows.append(row)
    if require_all and missing:
        preview = "\n".join(missing[:12])
        raise FileNotFoundError(
            f"Missing {len(missing)} of {len(expected)} downstream runs:\n{preview}"
        )
    return pd.DataFrame(rows), runs


def collect_task_results(
    runs: Dict[Tuple[str, str, str, int], Dict[str, Any]]
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for (dataset, model, initialization, seed), run in runs.items():
        metrics = run["metrics"]
        test = metrics["test"]
        task_metrics = test.get("task_metrics")
        if not task_metrics:
            task_metrics = [
                {
                    "task_index": 0,
                    "task": metrics.get("task_names", [dataset])[0],
                    **{metric: test.get(metric) for metric in METRICS},
                    "n": test.get("n"),
                    "positive_rate": test.get("positive_rate"),
                }
            ]
        for task in task_metrics:
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "initialization": initialization,
                    "seed": seed,
                    "task_index": int(task["task_index"]),
                    "task": task["task"],
                    "n": task.get("n"),
                    "positive_rate": task.get("positive_rate"),
                    **{metric: task.get(metric) for metric in METRICS},
                }
            )
    return pd.DataFrame(rows)


def aggregate_results(per_seed: pd.DataFrame) -> pd.DataFrame:
    group_columns = [
        "dataset",
        "dataset_display_name",
        "num_tasks",
        "model",
        "model_display_name",
        "initialization",
        "initialization_display_name",
    ]
    value_columns = list(METRICS) + ["best_epoch"]
    aggregated = per_seed.groupby(group_columns, sort=False)[value_columns].agg(
        ["mean", "std"]
    )
    aggregated.columns = [f"{metric}_{stat}" for metric, stat in aggregated.columns]
    return aggregated.reset_index()


def six_performance_table(
    aggregated: pd.DataFrame, dataset_names: Sequence[str]
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for initialization in INIT_ORDER:
        for model_name in MODEL_ORDER:
            selected = aggregated[
                (aggregated["model"] == model_name)
                & (aggregated["initialization"] == initialization)
            ]
            row: Dict[str, Any] = {
                "initialization": INIT_NAMES[initialization],
                "model": DISPLAY_NAMES[model_name],
            }
            for dataset_name in dataset_names:
                dataset_row = selected[selected["dataset"] == dataset_name]
                if dataset_row.empty:
                    row[f"{dataset_name}_roc_auc_mean"] = np.nan
                    row[f"{dataset_name}_roc_auc_std"] = np.nan
                    row[f"{dataset_name}_roc_auc"] = "missing"
                    continue
                mean = float(dataset_row.iloc[0]["roc_auc_mean"])
                std = float(dataset_row.iloc[0]["roc_auc_std"])
                row[f"{dataset_name}_roc_auc_mean"] = mean
                row[f"{dataset_name}_roc_auc_std"] = std
                row[f"{dataset_name}_roc_auc"] = f"{mean:.4f} ± {std:.4f}"
            rows.append(row)
    return pd.DataFrame(rows)


def _subplot_grid(count: int, columns: int = 3) -> Tuple[Any, np.ndarray]:
    columns = min(columns, max(count, 1))
    rows = math.ceil(count / columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=(5.2 * columns, 4.2 * rows), squeeze=False
    )
    flat = axes.ravel()
    for axis in flat[count:]:
        axis.set_visible(False)
    return fig, flat


def _performance_bars(
    aggregated: pd.DataFrame, cfg: Dict[str, Any], figure_dir: Path
) -> None:
    dataset_names = _dataset_names(cfg)
    fig, axes = _subplot_grid(len(dataset_names))
    width = 0.34
    for axis, dataset_name in zip(axes, dataset_names):
        subset = aggregated[aggregated["dataset"] == dataset_name]
        x = np.arange(len(MODEL_ORDER), dtype=float)
        for offset, initialization in zip((-0.5, 0.5), INIT_ORDER):
            means, stds = [], []
            for model_name in MODEL_ORDER:
                row = subset[
                    (subset["model"] == model_name)
                    & (subset["initialization"] == initialization)
                ].iloc[0]
                means.append(row["roc_auc_mean"])
                stds.append(row["roc_auc_std"])
            axis.bar(
                x + offset * width,
                means,
                width=width,
                yerr=stds,
                capsize=3,
                label=INIT_NAMES[initialization],
                color="#4477AA" if initialization == "pretrained" else "#CC6677",
                alpha=0.9,
            )
        axis.set_xticks(x)
        axis.set_xticklabels([DISPLAY_NAMES[name] for name in MODEL_ORDER])
        axis.set_title(cfg["datasets"][dataset_name]["display_name"])
        axis.set_xlabel("Model")
        axis.set_ylim(0.45, 1.0)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Test ROC-AUC (mean ± SD, 3 seeds)")
    axes[len(dataset_names) - 1].legend(frameon=False, loc="lower right")
    fig.suptitle("Scaffold-split downstream performance")
    fig.tight_layout()
    fig.savefig(figure_dir / "performance_bars.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _pretraining_delta_heatmap(
    aggregated: pd.DataFrame, cfg: Dict[str, Any], figure_dir: Path
) -> None:
    dataset_names = _dataset_names(cfg)
    delta = np.zeros((len(MODEL_ORDER), len(dataset_names)), dtype=float)
    for row_index, model_name in enumerate(MODEL_ORDER):
        for column_index, dataset_name in enumerate(dataset_names):
            subset = aggregated[
                (aggregated["model"] == model_name)
                & (aggregated["dataset"] == dataset_name)
            ]
            pretrained = float(
                subset[subset["initialization"] == "pretrained"].iloc[0]["roc_auc_mean"]
            )
            scratch = float(
                subset[subset["initialization"] == "scratch"].iloc[0]["roc_auc_mean"]
            )
            delta[row_index, column_index] = pretrained - scratch
    fig, ax = plt.subplots(figsize=(max(9, 1.7 * len(dataset_names)), 4.5))
    bound = max(0.01, float(np.nanmax(np.abs(delta))))
    sns.heatmap(
        delta,
        annot=True,
        fmt="+.4f",
        center=0,
        vmin=-bound,
        vmax=bound,
        cmap="vlag",
        xticklabels=[cfg["datasets"][name]["display_name"] for name in dataset_names],
        yticklabels=[DISPLAY_NAMES[name] for name in MODEL_ORDER],
        ax=ax,
    )
    ax.set_title("ROC-AUC gain: pretrained − scratch")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Model")
    fig.tight_layout()
    fig.savefig(figure_dir / "pretraining_delta_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _representative_run(
    runs: Dict[Tuple[str, str, str, int], Dict[str, Any]],
    per_seed: pd.DataFrame,
    dataset_name: str,
    model_name: str,
    initialization: str,
) -> Dict[str, Any]:
    subset = per_seed[
        (per_seed["dataset"] == dataset_name)
        & (per_seed["model"] == model_name)
        & (per_seed["initialization"] == initialization)
    ]
    mean = float(subset["roc_auc"].mean())
    selected = subset.iloc[(subset["roc_auc"] - mean).abs().argmin()]
    return runs[(dataset_name, model_name, initialization, int(selected["seed"]))]


def _prediction_vectors(frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    selected = frame.copy()
    selected["label"] = pd.to_numeric(selected["label"], errors="coerce")
    mask = selected["label"].notna() & selected["probability"].notna()
    if "observed" in selected:
        mask &= selected["observed"].astype(bool)
    selected = selected.loc[mask]
    return (
        selected["label"].to_numpy(dtype=np.int64),
        selected["probability"].to_numpy(dtype=np.float64),
        selected,
    )


def _prediction_classes(run: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    labels, probabilities, frame = _prediction_vectors(run["predictions"])
    thresholds = run["metrics"]["selected_threshold_from_validation"]
    if "task_index" in frame and isinstance(thresholds, list):
        threshold_array = np.asarray(thresholds, dtype=np.float64)
        row_thresholds = threshold_array[frame["task_index"].to_numpy(dtype=np.int64)]
    else:
        row_thresholds = float(thresholds)
    return labels, (probabilities >= row_thresholds).astype(np.int64)


def _roc_pr_curves(
    runs: Dict[Tuple[str, str, str, int], Dict[str, Any]],
    per_seed: pd.DataFrame,
    cfg: Dict[str, Any],
    figure_dir: Path,
) -> None:
    dataset_names = _dataset_names(cfg)
    for curve_name in ("roc", "precision_recall"):
        fig, axes = _subplot_grid(len(dataset_names))
        for axis, dataset_name in zip(axes, dataset_names):
            prevalence = None
            for model_name in MODEL_ORDER:
                for initialization in INIT_ORDER:
                    run = _representative_run(
                        runs, per_seed, dataset_name, model_name, initialization
                    )
                    labels, probabilities, _ = _prediction_vectors(run["predictions"])
                    prevalence = float(labels.mean()) if labels.size else prevalence
                    if np.unique(labels).size < 2:
                        continue
                    scores = per_seed[
                        (per_seed["dataset"] == dataset_name)
                        & (per_seed["model"] == model_name)
                        & (per_seed["initialization"] == initialization)
                    ]["roc_auc"]
                    label = (
                        f"{DISPLAY_NAMES[model_name]} {INIT_NAMES[initialization]} "
                        f"({scores.mean():.3f}±{scores.std():.3f})"
                    )
                    if curve_name == "roc":
                        x, y, _ = roc_curve(labels, probabilities)
                    else:
                        y, x, _ = precision_recall_curve(labels, probabilities)
                    axis.plot(
                        x,
                        y,
                        color=COLORS[model_name],
                        linestyle=LINESTYLES[initialization],
                        linewidth=1.6,
                        label=label,
                    )
            if curve_name == "roc":
                axis.plot((0, 1), (0, 1), "k:", linewidth=1)
                axis.set(xlabel="False positive rate", ylabel="True positive rate")
            else:
                if prevalence is not None:
                    axis.axhline(prevalence, color="black", linestyle=":", linewidth=1)
                axis.set(xlabel="Recall", ylabel="Precision")
            axis.set_title(cfg["datasets"][dataset_name]["display_name"])
            axis.grid(alpha=0.25)
        axes[len(dataset_names) - 1].legend(frameon=False, fontsize=7, loc="lower left")
        title = "Test ROC curves" if curve_name == "roc" else "Test precision-recall curves"
        fig.suptitle(
            title
            + " (micro curves for multitask datasets; legend reports macro 3-seed mean±SD)"
        )
        fig.tight_layout()
        fig.savefig(figure_dir / f"{curve_name}_curves.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def _calibration_and_confusion(
    runs: Dict[Tuple[str, str, str, int], Dict[str, Any]],
    per_seed: pd.DataFrame,
    cfg: Dict[str, Any],
    figure_dir: Path,
) -> None:
    dataset_names = _dataset_names(cfg)
    fig, axes = _subplot_grid(len(dataset_names))
    for axis, dataset_name in zip(axes, dataset_names):
        for model_name in MODEL_ORDER:
            for initialization in INIT_ORDER:
                run = _representative_run(
                    runs, per_seed, dataset_name, model_name, initialization
                )
                labels, probabilities, _ = _prediction_vectors(run["predictions"])
                if labels.size < 2:
                    continue
                observed, predicted = calibration_curve(
                    labels, probabilities, n_bins=10, strategy="quantile"
                )
                axis.plot(
                    predicted,
                    observed,
                    color=COLORS[model_name],
                    linestyle=LINESTYLES[initialization],
                    marker="o",
                    markersize=2.5,
                    label=f"{DISPLAY_NAMES[model_name]} {INIT_NAMES[initialization]}",
                )
        axis.plot((0, 1), (0, 1), "k:", linewidth=1)
        axis.set(
            title=cfg["datasets"][dataset_name]["display_name"],
            xlabel="Mean predicted probability",
            ylabel="Observed positive fraction",
        )
        axis.grid(alpha=0.25)
    axes[len(dataset_names) - 1].legend(frameon=False, fontsize=7)
    fig.suptitle("Reliability diagrams (representative seed; micro for multitask datasets)")
    fig.tight_layout()
    fig.savefig(figure_dir / "calibration_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(
        len(dataset_names),
        len(INIT_ORDER) * len(MODEL_ORDER),
        figsize=(18, 3.1 * len(dataset_names)),
        squeeze=False,
    )
    for dataset_index, dataset_name in enumerate(dataset_names):
        for initialization_index, initialization in enumerate(INIT_ORDER):
            for model_index, model_name in enumerate(MODEL_ORDER):
                column = initialization_index * len(MODEL_ORDER) + model_index
                axis = axes[dataset_index, column]
                run = _representative_run(
                    runs, per_seed, dataset_name, model_name, initialization
                )
                labels, predictions = _prediction_classes(run)
                matrix = confusion_matrix(labels, predictions, labels=[0, 1])
                sns.heatmap(
                    matrix,
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    cbar=False,
                    square=True,
                    ax=axis,
                )
                axis.set_title(
                    f"{DISPLAY_NAMES[model_name]}\n{INIT_NAMES[initialization]}",
                    fontsize=8,
                )
                axis.set_xlabel("Predicted")
                axis.set_ylabel(
                    f"{cfg['datasets'][dataset_name]['display_name']}\nActual"
                    if column == 0
                    else ""
                )
    fig.suptitle(
        "Confusion matrices (validation-selected per-task thresholds; representative seed)"
    )
    fig.tight_layout()
    fig.savefig(figure_dir / "confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _learning_curves(
    runs: Dict[Tuple[str, str, str, int], Dict[str, Any]],
    cfg: Dict[str, Any],
    figure_dir: Path,
) -> None:
    dataset_names = _dataset_names(cfg)
    fig, axes = plt.subplots(
        len(dataset_names),
        len(MODEL_ORDER),
        figsize=(16, 3.6 * len(dataset_names)),
        sharey=True,
        squeeze=False,
    )
    for row_index, dataset_name in enumerate(dataset_names):
        for column_index, model_name in enumerate(MODEL_ORDER):
            axis = axes[row_index, column_index]
            for initialization in INIT_ORDER:
                histories = [
                    run["history"].set_index("epoch")["valid_roc_auc"]
                    for key, run in runs.items()
                    if key[0] == dataset_name
                    and key[1] == model_name
                    and key[2] == initialization
                ]
                aligned = pd.concat(histories, axis=1)
                mean = aligned.mean(axis=1)
                std = aligned.std(axis=1).fillna(0.0)
                color = "#4477AA" if initialization == "pretrained" else "#CC6677"
                axis.plot(mean.index, mean, color=color, label=INIT_NAMES[initialization])
                axis.fill_between(
                    mean.index.to_numpy(),
                    (mean - std).to_numpy(),
                    (mean + std).to_numpy(),
                    color=color,
                    alpha=0.16,
                )
            axis.set_title(
                f"{cfg['datasets'][dataset_name]['display_name']} · {DISPLAY_NAMES[model_name]}"
            )
            axis.set_xlabel("Epoch")
            axis.grid(alpha=0.25)
            if column_index == 0:
                axis.set_ylabel("Validation macro ROC-AUC")
            if row_index == 0 and column_index == len(MODEL_ORDER) - 1:
                axis.legend(frameon=False)
    fig.suptitle("Fine-tuning learning curves (mean ± SD across seeds)")
    fig.tight_layout()
    fig.savefig(figure_dir / "learning_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _task_roc_auc_plot(
    task_aggregated: pd.DataFrame, cfg: Dict[str, Any], figure_dir: Path
) -> None:
    multitask_names = [
        name
        for name, spec in cfg["datasets"].items()
        if len(downstream_task_names(spec)) > 1
    ]
    if not multitask_names or task_aggregated.empty:
        return
    fig, axes = _subplot_grid(len(multitask_names), columns=2)
    for axis, dataset_name in zip(axes, multitask_names):
        subset = task_aggregated[task_aggregated["dataset"] == dataset_name]
        for model_name in MODEL_ORDER:
            for initialization in INIT_ORDER:
                selected = subset[
                    (subset["model"] == model_name)
                    & (subset["initialization"] == initialization)
                ].sort_values("task_index")
                axis.plot(
                    selected["task_index"],
                    selected["roc_auc_mean"],
                    color=COLORS[model_name],
                    linestyle=LINESTYLES[initialization],
                    marker="o",
                    markersize=2.5,
                    linewidth=1.2,
                    label=f"{DISPLAY_NAMES[model_name]} {INIT_NAMES[initialization]}",
                )
        axis.set_title(cfg["datasets"][dataset_name]["display_name"])
        axis.set_xlabel("Task index")
        axis.set_ylabel("Test task ROC-AUC")
        axis.set_ylim(0.35, 1.0)
        axis.grid(alpha=0.25)
    axes[len(multitask_names) - 1].legend(frameon=False, fontsize=7)
    fig.suptitle("Per-task ROC-AUC (mean across seeds)")
    fig.tight_layout()
    fig.savefig(figure_dir / "task_roc_auc.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _markdown_table(table: pd.DataFrame, cfg: Dict[str, Any]) -> str:
    dataset_names = _dataset_names(cfg)
    header = ["Initialization", "Model"] + [
        f"{cfg['datasets'][name]['display_name']} ROC-AUC" for name in dataset_names
    ]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * 2 + "---:|" * len(dataset_names),
    ]
    for _, row in table.iterrows():
        values = [row["initialization"], row["model"]] + [
            row[f"{name}_roc_auc"] for name in dataset_names
        ]
        lines.append("| " + " | ".join(str(value) for value in values) + " |")
    return "\n".join(lines)


def _flatten_aggregated_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [
        column
        if isinstance(column, str)
        else "_".join(str(part) for part in column if str(part))
        for column in frame.columns
    ]
    return frame


def build_downstream_report(cfg: Dict[str, Any], require_all: bool = True) -> Path:
    output_root = project_path(cfg, cfg["training"]["output_dir"])
    figure_dir = output_root / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    per_seed, runs = collect_downstream_runs(cfg, require_all=require_all)
    if per_seed.empty:
        raise FileNotFoundError(f"No completed downstream runs under {output_root}")
    aggregated = aggregate_results(per_seed)
    dataset_names = _dataset_names(cfg)
    six = six_performance_table(aggregated, dataset_names)
    task_results = collect_task_results(runs)
    task_group_columns = [
        "dataset",
        "model",
        "initialization",
        "task_index",
        "task",
    ]
    if task_results.empty:
        task_aggregated = pd.DataFrame()
    else:
        task_aggregated = _flatten_aggregated_columns(
            task_results.groupby(task_group_columns, sort=False)[list(METRICS)]
            .agg(["mean", "std"])
            .reset_index()
        )
    per_seed.to_csv(output_root / "per_seed_results.csv", index=False)
    aggregated.to_csv(output_root / "aggregated_results.csv", index=False)
    six.to_csv(output_root / "six_performance_comparison.csv", index=False)
    task_results.to_csv(output_root / "per_task_results.csv", index=False)
    task_aggregated.to_csv(output_root / "per_task_aggregated_results.csv", index=False)

    if require_all:
        _performance_bars(aggregated, cfg, figure_dir)
        _pretraining_delta_heatmap(aggregated, cfg, figure_dir)
        _roc_pr_curves(runs, per_seed, cfg, figure_dir)
        _calibration_and_confusion(runs, per_seed, cfg, figure_dir)
        _learning_curves(runs, cfg, figure_dir)
        _task_roc_auc_plot(task_aggregated, cfg, figure_dir)

    dataset_summary = ", ".join(
        f"{cfg['datasets'][name]['display_name']} "
        f"({len(downstream_task_names(cfg['datasets'][name]))} task)"
        for name in dataset_names
    )
    report = f"""# MoleculeNet 六数据集迁移学习结果

数据集与任务数：{dataset_summary}。

主指标为 held-out scaffold test ROC-AUC，报告 3 个训练 seed 的均值 ± 样本标准差；
多任务数据集先逐任务计算 ROC-AUC，再对具有正负两类的任务做宏平均。缺失标签在
loss 和指标中均被 mask。每个模型使用相同划分与优化设置；`Pretrained` 仅载入
ZINC-250K backbone，重新初始化对应维度的分类头，再端到端微调；`Scratch` 从
随机初始化端到端训练。阈值指标的每任务决策阈值只由验证集选择。

{_markdown_table(six, cfg)}

逐 seed 数值见 `per_seed_results.csv`，逐任务数值见 `per_task_results.csv`，完整
聚合指标见 `aggregated_results.csv`。所有最佳权重位于
`<dataset>/<model>/<initialization>/seed_<seed>/best.pt`，分析图位于 `figures/`。
"""
    report_path = output_root / "DOWNSTREAM_PERFORMANCE_RESULTS.md"
    report_path.write_text(report, encoding="utf-8")
    display_columns = ["initialization", "model"] + [
        f"{name}_roc_auc" for name in dataset_names
    ]
    print(
        "\n[SIX-PERFORMANCES: test macro ROC-AUC mean ± SD across 3 seeds]",
        flush=True,
    )
    print(six[display_columns].to_string(index=False), flush=True)
    print(f"[downstream-report] {report_path}", flush=True)
    return report_path
