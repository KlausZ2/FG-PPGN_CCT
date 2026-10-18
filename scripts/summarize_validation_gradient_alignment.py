#!/usr/bin/env python3
"""Summarize the validation-gradient node-addition experiment."""
from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONTEXT_DIR = ROOT / "context_aware_wl"
RUNS_DIR = CONTEXT_DIR / "runs"
DEFAULT_DATASETS = (
    "MUTAG",
    "PTC_MR",
    "ENZYMES",
    "IMDB-BINARY",
    "COX2",
    "PROTEINS",
    "NCI1",
)
RATIOS = (0.05, 0.10, 0.20)
THRESHOLDS = (-0.10, -0.05, 0.0, 0.05, 0.10)
DEFAULT_ANCHOR_BUDGET_DATASETS = (
    "ENZYMES",
    "IMDB-BINARY",
    "PROTEINS",
    "NCI1",
)


def threshold_tag(value: float) -> str:
    sign = "m" if value < 0.0 else "p"
    return f"{sign}{abs(value):.2f}".replace(".", "")


def load_single(path: Path) -> dict:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if len(rows) != 1:
        raise RuntimeError(f"expected one row in {path}, found {len(rows)}")
    return rows[0]


def baseline_path(dataset: str) -> Path:
    return (
        RUNS_DIR
        / f"node_add_hard_negative_formal_{dataset.lower()}_baseline"
        / "context_aware_gnn_rows.json"
    )


def load_class_scalers(dataset: str) -> np.ndarray | None:
    run_dir = baseline_path(dataset).parent
    candidates = sorted(run_dir.glob("**/wl_context_gnn.npz"))
    if not candidates:
        return None
    with np.load(candidates[0]) as payload:
        if "class_scalers" not in payload:
            return None
        return np.asarray(payload["class_scalers"], dtype=float)


def gate_tag(dataset: str, anchor_budget_datasets: set[str], anchor_budget: int) -> str:
    anchor_tag = f"a{anchor_budget}" if dataset in anchor_budget_datasets else ""
    return f"jointsw_k1{anchor_tag}_e080_w050"


def anchor_budget_for_dataset(
    dataset: str,
    anchor_budget_datasets: set[str],
    anchor_budget: int,
    proteins_anchor_budget: int,
    nci1_anchor_budget: int,
) -> int:
    if dataset not in anchor_budget_datasets:
        return 0
    if dataset == "PROTEINS":
        return int(proteins_anchor_budget)
    return int(nci1_anchor_budget if dataset == "NCI1" else anchor_budget)


def strict_path(
    dataset: str,
    ratio: float,
    anchor_budget_datasets: set[str],
    anchor_budget: int,
) -> Path:
    return (
        RUNS_DIR
        / (
            f"node_add_hard_negative_{gate_tag(dataset, anchor_budget_datasets, anchor_budget)}_"
            f"{dataset.lower()}_edge{int(round(ratio * 100)):02d}"
        )
        / "context_aware_gnn_rows.json"
    )


def aligned_path(
    dataset: str,
    ratio: float,
    threshold: float,
    anchor_budget_datasets: set[str],
    anchor_budget: int,
) -> Path:
    return (
        RUNS_DIR
        / (
            f"node_add_valgrad_{gate_tag(dataset, anchor_budget_datasets, anchor_budget)}_"
            f"{dataset.lower()}_"
            f"edge{int(round(ratio * 100)):02d}_g{threshold_tag(threshold)}"
        )
        / "context_aware_gnn_rows.json"
    )


def row_metrics(row: dict) -> dict:
    payload = json.loads(row["confusion_matrix"])
    confusion = payload["matrix"]
    labels = payload.get("labels", list(range(len(confusion))))
    diagnostics = json.loads(row.get("augmentation_diagnostics") or "{}")
    total = sum(sum(matrix_row) for matrix_row in confusion)
    correct = sum(confusion[index][index] for index in range(len(confusion)))
    recalls = [
        confusion[index][index] / sum(confusion[index]) if sum(confusion[index]) else 0.0
        for index in range(len(confusion))
    ]
    return {
        "oof_accuracy": correct / total,
        "balanced_accuracy": sum(recalls) / len(recalls),
        "fold_mean": float(row["test_acc_mean"]),
        "fold_std": float(row["test_acc_std"]),
        "confusion": confusion,
        "labels": labels,
        "recalls": recalls,
        "diagnostics": diagnostics,
    }


def percent(value: float) -> str:
    if not math.isfinite(value):
        return "n/a"
    return f"{value * 100:.2f}%"


def delta(value: float) -> str:
    if not math.isfinite(value):
        return "n/a"
    return f"{value * 100:+.2f} pp"


def confusion_table(metrics: dict) -> list[str]:
    labels = metrics["labels"]
    matrix = metrics["confusion"]
    header = "| True \\ Pred | " + " | ".join(str(label) for label in labels) + " | Recall |"
    separator = "|---|" + "---:|" * (len(labels) + 1)
    lines = [header, separator]
    for index, label in enumerate(labels):
        lines.append(
            f"| {label} | "
            + " | ".join(str(value) for value in matrix[index])
            + f" | {percent(metrics['recalls'][index])} |"
        )
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=CONTEXT_DIR / "node_addition_validation_gradient_jointsw_all7.csv",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=CONTEXT_DIR / "NODE_ADDITION_VALIDATION_GRADIENT_JOINTSW_ALL7_REPORT.md",
    )
    parser.add_argument("--anchor-budget", type=int, default=8)
    parser.add_argument("--proteins-anchor-budget", type=int, default=4)
    parser.add_argument("--nci1-anchor-budget", type=int, default=1)
    parser.add_argument(
        "--anchor-budget-datasets",
        nargs="+",
        default=list(DEFAULT_ANCHOR_BUDGET_DATASETS),
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Summarize completed conditions and list missing artifacts instead of failing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = tuple(dataset.upper() for dataset in args.datasets)
    anchor_budget_datasets = {
        dataset.upper() for dataset in args.anchor_budget_datasets
    }
    missing: list[Path] = []

    def load_if_present(path: Path) -> dict | None:
        if path.exists():
            return row_metrics(load_single(path))
        missing.append(path)
        if not args.allow_missing:
            raise FileNotFoundError(path)
        return None

    baselines = {
        dataset: metrics
        for dataset in datasets
        if (
            metrics := load_if_present(baseline_path(dataset))
        ) is not None
    }
    strict = {}
    for dataset in datasets:
        if dataset not in baselines:
            continue
        for ratio in RATIOS:
            metrics = load_if_present(
                strict_path(
                    dataset,
                    ratio,
                    anchor_budget_datasets,
                    anchor_budget_for_dataset(
                        dataset,
                        anchor_budget_datasets,
                        int(args.anchor_budget),
                        int(args.proteins_anchor_budget),
                        int(args.nci1_anchor_budget),
                    ),
                )
            )
            if metrics is not None:
                strict[(dataset, ratio)] = metrics
    records: list[dict] = []
    aligned_metrics: dict[tuple[str, float, float], dict] = {}
    for dataset in datasets:
        if dataset not in baselines:
            continue
        for ratio in RATIOS:
            for threshold in THRESHOLDS:
                metrics = load_if_present(
                    aligned_path(
                        dataset,
                        ratio,
                        threshold,
                        anchor_budget_datasets,
                        anchor_budget_for_dataset(
                            dataset,
                            anchor_budget_datasets,
                            int(args.anchor_budget),
                            int(args.proteins_anchor_budget),
                            int(args.nci1_anchor_budget),
                        ),
                    )
                )
                if metrics is None:
                    continue
                aligned_metrics[(dataset, ratio, threshold)] = metrics
                diagnostics = metrics["diagnostics"]
                generated = diagnostics.get("node_add_hard_negative_generated_count", 0.0)
                wl_evaluated = diagnostics.get(
                    "node_add_hard_negative_wl_evaluated_count", 0.0
                )
                record = {
                    "dataset": dataset,
                    "nominal_edge_ratio": ratio,
                    "alignment_threshold": threshold,
                    "achieved_edge_ratio": diagnostics.get(
                        "node_add_hard_negative_actual_edge_ratio", 0.0
                    ),
                    "generated": generated,
                    "wl_evaluated": wl_evaluated,
                    "wl_evaluation_rate": wl_evaluated / generated if generated else 0.0,
                    "pre_alignment_accepted": diagnostics.get(
                        "node_add_hard_negative_pre_alignment_selected_count", 0.0
                    ),
                    "final_accepted": diagnostics.get(
                        "node_add_hard_negative_selected_count", 0.0
                    ),
                    "pre_alignment_acceptance_rate": diagnostics.get(
                        "node_add_hard_negative_pre_alignment_acceptance_rate", 0.0
                    ),
                    "alignment_retention_rate": diagnostics.get(
                        "node_add_hard_negative_alignment_retention_rate", 0.0
                    ),
                    "final_acceptance_rate": diagnostics.get(
                        "node_add_hard_negative_acceptance_rate", 0.0
                    ),
                    "positive_alignment_rate": diagnostics.get(
                        "node_add_hard_negative_positive_alignment_rate", 0.0
                    ),
                    "mean_alignment": diagnostics.get(
                        "node_add_hard_negative_validation_alignment", 0.0
                    ),
                    "augmentation_active": wl_evaluated > 0.0,
                    "baseline_oof_accuracy": baselines[dataset]["oof_accuracy"],
                    "strict_no_alignment_oof_accuracy": (
                        strict[(dataset, ratio)]["oof_accuracy"]
                        if (dataset, ratio) in strict
                        else float("nan")
                    ),
                    "aligned_oof_accuracy": metrics["oof_accuracy"],
                    "baseline_balanced_accuracy": baselines[dataset]["balanced_accuracy"],
                    "aligned_balanced_accuracy": metrics["balanced_accuracy"],
                    "balanced_accuracy_delta_vs_baseline": (
                        metrics["balanced_accuracy"] - baselines[dataset]["balanced_accuracy"]
                    ),
                    "delta_vs_baseline": metrics["oof_accuracy"] - baselines[dataset]["oof_accuracy"],
                    "delta_vs_strict_no_alignment": (
                        metrics["oof_accuracy"] - strict[(dataset, ratio)]["oof_accuracy"]
                        if (dataset, ratio) in strict
                        else float("nan")
                    ),
                    "fold_test_accuracy_mean": metrics["fold_mean"],
                    "fold_test_accuracy_std": metrics["fold_std"],
                    "class_recalls": json.dumps(metrics["recalls"]),
                    "confusion_matrix": json.dumps(metrics["confusion"]),
                }
                records.append(record)

    if not records:
        raise RuntimeError("no completed aligned conditions were found")

    csv_path = args.csv_path.resolve()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

    completed_datasets = [
        dataset
        for dataset in datasets
        if dataset in baselines
        and all((dataset, ratio) in strict for ratio in RATIOS)
        and all(
            (dataset, ratio, threshold) in aligned_metrics
            for ratio in RATIOS
            for threshold in THRESHOLDS
        )
    ]
    active_datasets = [
        dataset
        for dataset in completed_datasets
        if any(
            row["dataset"] == dataset and row["augmentation_active"]
            for row in records
        )
    ]
    inactive_datasets = [
        dataset for dataset in completed_datasets if dataset not in active_datasets
    ]
    analysis_records = [row for row in records if row["dataset"] in active_datasets]
    if not analysis_records:
        raise RuntimeError("no complete dataset has any jointly WL-evaluated candidates")

    macro_rows = []
    for ratio in RATIOS:
        for threshold in THRESHOLDS:
            selected = [
                row
                for row in analysis_records
                if row["nominal_edge_ratio"] == ratio
                and row["alignment_threshold"] == threshold
            ]
            macro_rows.append(
                {
                    "ratio": ratio,
                    "threshold": threshold,
                    "datasets": len(selected),
                    "oof": sum(row["aligned_oof_accuracy"] for row in selected) / len(selected),
                    "baseline": sum(row["baseline_oof_accuracy"] for row in selected) / len(selected),
                    "strict": sum(row["strict_no_alignment_oof_accuracy"] for row in selected)
                    / len(selected),
                    "retention": sum(row["alignment_retention_rate"] for row in selected)
                    / len(selected),
                }
            )

    best_by_dataset = {
        dataset: max(
            (row for row in records if row["dataset"] == dataset),
            key=lambda row: row["aligned_oof_accuracy"],
        )
        for dataset in datasets
        if any(row["dataset"] == dataset for row in records)
    }
    best_balanced_by_dataset = {
        dataset: max(
            (row for row in records if row["dataset"] == dataset),
            key=lambda row: row["aligned_balanced_accuracy"],
        )
        for dataset in datasets
        if any(row["dataset"] == dataset for row in records)
    }
    best_macro = max(macro_rows, key=lambda row: row["oof"])
    improves_strict = sum(
        row["delta_vs_strict_no_alignment"] > 1.0e-12
        for row in analysis_records
        if math.isfinite(row["delta_vs_strict_no_alignment"])
    )
    beats_baseline = sum(row["delta_vs_baseline"] > 1.0e-12 for row in analysis_records)
    ties_baseline = sum(
        abs(row["delta_vs_baseline"]) <= 1.0e-12 for row in analysis_records
    )
    threshold_means = {
        threshold: sum(
            row["aligned_oof_accuracy"]
            for row in analysis_records
            if row["alignment_threshold"] == threshold
        )
        / sum(row["alignment_threshold"] == threshold for row in analysis_records)
        for threshold in THRESHOLDS
    }
    best_average_threshold = max(threshold_means, key=threshold_means.get)

    report_path = args.report_path.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_text = "、".join(datasets)
    budgeted_in_report = [
        dataset for dataset in datasets if dataset in anchor_budget_datasets
    ]
    budget_groups: dict[int, list[str]] = {}
    for dataset in budgeted_in_report:
        budget = anchor_budget_for_dataset(
            dataset,
            anchor_budget_datasets,
            int(args.anchor_budget),
            int(args.proteins_anchor_budget),
            int(args.nci1_anchor_budget),
        )
        budget_groups.setdefault(budget, []).append(dataset)
    anchor_budget_description = (
        "扩展数据集的每 batch 随机联合评估 anchor 上限为："
        + "；".join(
            f"{'、'.join(group)}={budget}" for budget, group in sorted(budget_groups.items())
        )
        + "。超过预算的 anchor 同样 fail-closed。"
        if budget_groups
        else "本报告中的数据集不设每个 training batch 的 anchor 联合评估上限。"
    )
    feasibility_note = (
        "PROTEINS/NCI1 的较高 anchor-cap feasibility runs 在旧 timeout 下只能产生分散的 partial results，"
        "因此正式预算分别降为 4/1；所有被停止的 partial artifacts 均排除，不与正式结果混合。"
        if "NCI1" in datasets
        else ""
    )
    scalar_lines = [
        "## 各类别 WL scalars 与融合权重",
        "",
        "类别只有在 `max(a1,a2) >= 0.05` 时才生成候选；融合权重是非负 scalars 的行归一化值。",
        "",
        "| Dataset | Class | a1 | a2 | w1 | w2 | Eligible |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for dataset in datasets:
        scalers = load_class_scalers(dataset)
        if scalers is None:
            continue
        labels = baselines.get(dataset, {}).get("labels", range(len(scalers)))
        for position, values in enumerate(scalers):
            a1 = max(0.0, float(values[0]))
            a2 = max(0.0, float(values[1]))
            total = a1 + a2
            w1 = a1 / total if total > 1.0e-12 else 0.0
            w2 = a2 / total if total > 1.0e-12 else 0.0
            label = labels[position] if position < len(labels) else position
            scalar_lines.append(
                f"| {dataset} | {label} | {a1:.5f} | {a2:.5f} | "
                f"{w1:.3f} | {w2:.3f} | {'yes' if max(a1, a2) >= 0.05 else 'no'} |"
            )
    lines = [
        "# 新增节点 hard negative：validation-gradient alignment 实验",
        "",
        f"完成日期：{datetime.now(timezone.utc).date().isoformat()} UTC。"
        f"数据集为 {dataset_text}；每个条件使用固定五折 nested CV。",
        "",
        "## 方法",
        "",
        "第一阶段同时计算 1-WL 与 2-WL，并按 anchor 类别对应的两个 WL scalars 归一化加权："
        "`s_WL=(a1*s_1WL+a2*s_2WL)/(a1+a2)`；strict gate 为 `s_GNN >= 0.8` 且 `1-s_WL >= 0.5`。",
        "为控制精确 2-WL 成本，每个 anchor 只联合评估 1 个候选；其余生成候选明确忽略且不能通过筛选。",
        anchor_budget_description,
        *([feasibility_note] if feasibility_note else []),
        "每个 epoch 在完整 validation fold 上计算一次分类交叉熵梯度；随后对每个初筛候选单独计算 hard-negative loss 梯度。",
        "两个梯度只在 GNN shared encoder 参数上计算余弦，排除 classifier 和 projector。",
        "只有 `cos(g_candidate, g_validation) >= threshold` 的候选才进入 node-addition loss。test fold 不参与梯度计算。",
        "",
        *scalar_lines,
        "",
        "## 完成状态",
        "",
        f"- 完整条件集：{len(completed_datasets)}/{len(datasets)} 个数据集（{'、'.join(completed_datasets) or '无'}）。",
        f"- 有效增强数据集：{len(active_datasets)} 个（{'、'.join(active_datasets) or '无'}）。",
        f"- 无有效候选的 null-control 数据集：{'、'.join(inactive_datasets) or '无'}。",
        f"- 缺失结果文件：{len(missing)} 个。",
        "",
        "## 全部结果",
        "",
        "| Dataset | Active | Edges | Grad threshold | Joint-WL evaluated | 初筛 accept | Alignment 保留 | 最终 accept | OOF | Balanced acc | vs baseline | vs strict/no-align |",
        "|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in records:
        lines.append(
            f"| {row['dataset']} | {'yes' if row['augmentation_active'] else 'no'} | "
            f"{percent(row['nominal_edge_ratio'])} | "
            f"{row['alignment_threshold']:+.2f} | "
            f"{percent(row['wl_evaluation_rate'])} | "
            f"{percent(row['pre_alignment_acceptance_rate'])} | "
            f"{percent(row['alignment_retention_rate'])} | "
            f"{percent(row['final_acceptance_rate'])} | "
            f"{percent(row['aligned_oof_accuracy'])} | "
            f"{percent(row['aligned_balanced_accuracy'])} | "
            f"{delta(row['delta_vs_baseline'])} | "
            f"{delta(row['delta_vs_strict_no_alignment'])} |"
        )

    lines.extend(
        [
            "",
            "## 有效增强数据集的 Macro OOF",
            "",
            "只有完整且确实联合评估过候选的数据集进入本表；null-control 不用于推断增强收益。",
            "",
            "| Edges | Grad threshold | N | Alignment 保留 | Macro OOF | vs baseline | vs strict/no-align |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in macro_rows:
        lines.append(
            f"| {percent(row['ratio'])} | {row['threshold']:+.2f} | "
            f"{row['datasets']} | "
            f"{percent(row['retention'])} | {percent(row['oof'])} | "
            f"{delta(row['oof'] - row['baseline'])} | {delta(row['oof'] - row['strict'])} |"
        )

    lines.extend(
        [
            "",
            "## 主要结论",
            "",
            f"- 在 {len(analysis_records)} 个有效 alignment 条件中，{improves_strict} 个优于相同扰动力度的 strict/no-alignment，"
            f"{beats_baseline} 个超过无 node-add baseline，另有 {ties_baseline} 个与 baseline 持平。",
            f"- 单一全局条件的最佳 Macro OOF 是 edges={percent(best_macro['ratio'])}、"
            f"threshold={best_macro['threshold']:+.2f}：{percent(best_macro['oof'])}，"
            f"比 baseline {delta(best_macro['oof'] - best_macro['baseline'])}，"
            f"比 strict/no-alignment {delta(best_macro['oof'] - best_macro['strict'])}。",
            f"- 把所有数据集和扰动力度平均后，threshold={best_average_threshold:+.2f} 的平均 OOF 最高："
            f"{percent(threshold_means[best_average_threshold])}。这表明过松或过严都不稳定。",
            "- 最佳阈值具有明显数据集依赖性，不能据此支持一个普适的固定阈值。",
            "- 没有任何联合 WL 评估候选的数据集属于 null control；其独立重跑产生的 accuracy 波动不能归因于 node addition。",
            "- 同一 nominal ratio/threshold 的初筛接受率会随训练轨迹变化：gradient gate 从第一轮更新开始改变模型，"
            "继而改变后续 epoch 的 GNN 相似度和第一阶段 gate；因此它不是对同一静态候选池的离线重筛。",
            "",
            "### 按数据集的事后最佳 OOF",
            "",
        ]
    )
    for dataset, row in best_by_dataset.items():
        if dataset not in active_datasets:
            continue
        baseline = baselines[dataset]
        aligned = aligned_metrics[
            (dataset, row["nominal_edge_ratio"], row["alignment_threshold"])
        ]
        recall_deltas = [
            aligned["recalls"][index] - baseline["recalls"][index]
            for index in range(len(aligned["recalls"]))
        ]
        recall_text = ", ".join(
            f"class {label}: {delta(change)}"
            for label, change in zip(aligned["labels"], recall_deltas)
        )
        lines.append(
            f"- {dataset}: edges={percent(row['nominal_edge_ratio'])}, threshold={row['alignment_threshold']:+.2f}, "
            f"OOF={percent(row['aligned_oof_accuracy'])} ({delta(row['delta_vs_baseline'])} vs baseline), "
            f"balanced acc={percent(row['aligned_balanced_accuracy'])}; recall 变化为 {recall_text}."
        )
    if "BZR" in best_balanced_by_dataset:
        bzr_balanced = best_balanced_by_dataset["BZR"]
        lines.extend(
            [
                "",
                f"BZR 的 accuracy 最优条件偏向多数类；若更关心类别均衡，BZR 的最高 balanced accuracy 条件是 "
                f"edges={percent(bzr_balanced['nominal_edge_ratio'])}、threshold={bzr_balanced['alignment_threshold']:+.2f}，"
                f"balanced acc={percent(bzr_balanced['aligned_balanced_accuracy'])}、OOF={percent(bzr_balanced['aligned_oof_accuracy'])}。",
            ]
        )
    lines.extend(
        [
            "",
            "### 评估边界",
            "",
            "Validation fold 在这里参与了样本筛选，因此它是 validation-guided training signal，同时还用于 early stopping。"
            f"Test fold 始终完全隔离，所以每个固定条件的 test OOF 可解释；但用这 {len(records)} 个 test OOF 事后挑出的最佳条件不是无偏模型选择结果。"
            "若要报告最终选定 threshold 的无偏性能，需要增加独立的 inner selection split 或在新 seeds/新 outer folds 上复验。",
        ]
    )

    lines.extend(["", "## 每个类别的 OOF confusion matrix", ""])
    for dataset in datasets:
        if dataset not in baselines:
            continue
        lines.extend([f"### {dataset} baseline（无 node addition）", ""])
        lines.extend(confusion_table(baselines[dataset]))
        lines.append("")
        for ratio in RATIOS:
            if (dataset, ratio) in strict:
                lines.extend(
                    [
                        f"### {dataset} / edges={percent(ratio)} / strict 初筛（无 gradient gate）",
                        "",
                        *confusion_table(strict[(dataset, ratio)]),
                        "",
                    ]
                )
            for threshold in THRESHOLDS:
                if (dataset, ratio, threshold) not in aligned_metrics:
                    continue
                lines.extend(
                    [
                        f"### {dataset} / edges={percent(ratio)} / grad threshold={threshold:+.2f}",
                        "",
                        *confusion_table(aligned_metrics[(dataset, ratio, threshold)]),
                        "",
                    ]
                )

    lines.extend(
        [
            "## 描述性最佳条件",
            "",
            "以下最佳值使用 test OOF 做事后汇总，只用于分析，不能当作无偏超参数选择结果。",
            "",
        ]
    )
    for dataset, row in best_by_dataset.items():
        if dataset not in active_datasets:
            continue
        lines.append(
            f"- {dataset}: edges={percent(row['nominal_edge_ratio'])}, threshold={row['alignment_threshold']:+.2f}, "
            f"OOF={percent(row['aligned_oof_accuracy'])}, vs baseline={delta(row['delta_vs_baseline'])}."
        )
    lines.append(
        f"- Macro: edges={percent(best_macro['ratio'])}, threshold={best_macro['threshold']:+.2f}, "
        f"OOF={percent(best_macro['oof'])}, vs baseline={delta(best_macro['oof'] - best_macro['baseline'])}."
    )
    lines.extend(
        [
            "",
            "## 未完成 artifacts",
            "",
            *(
                [f"- `{path.relative_to(ROOT)}`" for path in missing]
                if missing
                else ["无。"]
            ),
            "",
            "## Artifacts",
            "",
            f"- CSV: `{csv_path.relative_to(ROOT)}`",
            "- Small-three runs: `context_aware_wl/runs/node_add_valgrad_jointsw_k1_e080_w050_*`",
            f"- Anchor-budgeted runs: `context_aware_wl/runs/node_add_valgrad_jointsw_k1a{int(args.anchor_budget)}_e080_w050_*` and "
            f"`context_aware_wl/runs/node_add_valgrad_jointsw_k1a{int(args.proteins_anchor_budget)}_e080_w050_proteins_*` and "
            f"`context_aware_wl/runs/node_add_valgrad_jointsw_k1a{int(args.nci1_anchor_budget)}_e080_w050_nci1_*`",
            "- Per-run manifests/logs: `context_aware_wl/runs/validation_gradient_jointsw_*_logs/`",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {csv_path}")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
