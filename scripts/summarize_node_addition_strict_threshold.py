#!/usr/bin/env python3
"""Compare the original and strict node-addition mining thresholds."""
from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONTEXT_DIR = ROOT / "context_aware_wl"
RUNS_DIR = CONTEXT_DIR / "runs"
DATASETS = ("MUTAG", "PTC_MR", "BZR")
CONDITIONS = ("edge05", "edge10", "edge20")
RATIOS = {"edge05": 0.05, "edge10": 0.10, "edge20": 0.20}


def _load(path: Path) -> dict:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if len(rows) != 1:
        raise RuntimeError(f"expected one row in {path}, found {len(rows)}")
    return rows[0]


def load_baseline(dataset: str) -> dict:
    path = (
        RUNS_DIR
        / f"node_add_hard_negative_formal_{dataset.lower()}_baseline"
        / "context_aware_gnn_rows.json"
    )
    return _load(path)


def load_condition(dataset: str, condition: str, strict: bool) -> dict:
    prefix = "node_add_hard_negative_strict_e080_w050" if strict else "node_add_hard_negative_formal"
    path = RUNS_DIR / f"{prefix}_{dataset.lower()}_{condition}" / "context_aware_gnn_rows.json"
    return _load(path)


def metrics(row: dict) -> dict:
    confusion = json.loads(row["confusion_matrix"])["matrix"]
    diagnostics = json.loads(row.get("augmentation_diagnostics") or "{}")
    total = sum(map(sum, confusion))
    return {
        "oof_accuracy": sum(confusion[index][index] for index in range(len(confusion))) / total,
        "confusion": confusion,
        "acceptance_rate": diagnostics.get("node_add_hard_negative_acceptance_rate", 0.0),
        "accepted": diagnostics.get("node_add_hard_negative_selected_count", 0.0),
        "generated": diagnostics.get("node_add_hard_negative_generated_count", 0.0),
        "achieved_ratio": diagnostics.get("node_add_hard_negative_actual_edge_ratio", 0.0),
        "class_0_recall": confusion[0][0] / sum(confusion[0]),
        "class_1_recall": confusion[1][1] / sum(confusion[1]),
        "fold_mean": float(row["test_acc_mean"]),
        "fold_std": float(row["test_acc_std"]),
    }


def matrix_table(matrix: list[list[int]]) -> list[str]:
    return [
        "| True \\ Pred | 0 | 1 | Recall |",
        "|---|---:|---:|---:|",
        f"| 0 | {matrix[0][0]} | {matrix[0][1]} | {matrix[0][0] / sum(matrix[0]) * 100:.2f}% |",
        f"| 1 | {matrix[1][0]} | {matrix[1][1]} | {matrix[1][1] / sum(matrix[1]) * 100:.2f}% |",
    ]


def main() -> None:
    records: list[dict] = []
    baselines = {dataset: metrics(load_baseline(dataset)) for dataset in DATASETS}
    for dataset in DATASETS:
        for condition in CONDITIONS:
            loose = metrics(load_condition(dataset, condition, strict=False))
            strict = metrics(load_condition(dataset, condition, strict=True))
            records.append(
                {
                    "dataset": dataset,
                    "nominal_edge_ratio": RATIOS[condition],
                    "achieved_edge_ratio": strict["achieved_ratio"],
                    "loose_acceptance_rate": loose["acceptance_rate"],
                    "strict_acceptance_rate": strict["acceptance_rate"],
                    "acceptance_rate_reduction": loose["acceptance_rate"] - strict["acceptance_rate"],
                    "strict_generated": strict["generated"],
                    "strict_accepted": strict["accepted"],
                    "strict_candidate_utilization": strict["accepted"] / strict["generated"],
                    "baseline_oof_accuracy": baselines[dataset]["oof_accuracy"],
                    "loose_oof_accuracy": loose["oof_accuracy"],
                    "strict_oof_accuracy": strict["oof_accuracy"],
                    "strict_delta_vs_baseline": strict["oof_accuracy"] - baselines[dataset]["oof_accuracy"],
                    "strict_delta_vs_loose": strict["oof_accuracy"] - loose["oof_accuracy"],
                    "strict_fold_accuracy_mean": strict["fold_mean"],
                    "strict_fold_accuracy_std": strict["fold_std"],
                    "strict_class_0_recall": strict["class_0_recall"],
                    "strict_class_1_recall": strict["class_1_recall"],
                    "strict_confusion_matrix": json.dumps(strict["confusion"]),
                }
            )

    csv_path = CONTEXT_DIR / "node_addition_strict_threshold_small3.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

    macro_baseline = sum(item["oof_accuracy"] for item in baselines.values()) / len(DATASETS)
    macro_strict = {
        ratio: sum(
            row["strict_oof_accuracy"]
            for row in records
            if row["nominal_edge_ratio"] == ratio
        )
        / len(DATASETS)
        for ratio in RATIOS.values()
    }
    report_path = CONTEXT_DIR / "NODE_ADDITION_STRICT_THRESHOLD_SMALL3_REPORT.md"
    lines = [
        "# 新增节点 hard-negative：更强 threshold 实验",
        "",
        "日期：2026-09-10 UTC。除 threshold 外，数据、split、seed、模型、epoch、候选数、loss 权重均与上一轮一致。",
        "",
        "- 原 threshold：`s_GNN >= 0.5` 且 `1-s_WL >= 0.2`。",
        "- 新 threshold：`s_GNN >= 0.8` 且 `1-s_WL >= 0.5`。",
        "",
        "## Acceptance 与 accuracy",
        "",
        "| Dataset | Ratio | Old accept | Strict accept | Accepted | Old OOF | Strict OOF | vs baseline | vs old |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in records:
        lines.append(
            f"| {row['dataset']} | {row['nominal_edge_ratio'] * 100:.0f}% | "
            f"{row['loose_acceptance_rate'] * 100:.2f}% | {row['strict_acceptance_rate'] * 100:.2f}% | "
            f"{int(row['strict_accepted']):,}/{int(row['strict_generated']):,} | "
            f"{row['loose_oof_accuracy'] * 100:.2f}% | {row['strict_oof_accuracy'] * 100:.2f}% | "
            f"{row['strict_delta_vs_baseline'] * 100:+.2f} pp | {row['strict_delta_vs_loose'] * 100:+.2f} pp |"
        )
    lines.extend(
        [
            "",
            "这里的 accept rate 是 `accepted / eligible anchors`。每个 anchor 生成 4 个候选且最多接收 1 个，"
            "所以 `accepted / generated candidates = accept rate / 4`；严格阈值下实际候选保留率仅为 0.71%--5.12%。",
            "",
            "## 结论",
            "",
            "- 更强 threshold 达到了减少样本的目的：anchor accept rate 从旧设置的 16.35%--58.71% "
            "降为 2.84%--20.49%。",
            "- 但 9 个严格阈值条件全部没有超过各自 baseline。最接近 baseline 的是 PTC_MR 10%，仅低 0.29 pp；"
            "MUTAG 旧阈值 10% 的 +1.06 pp 增益则变为 -2.13 pp。",
            "- 严格阈值能缓解部分旧设置的失败：PTC_MR 5% 提高 4.65 pp、BZR 5% 提高 1.73 pp；"
            "但这只是相对旧 threshold 的恢复，仍未达到 baseline。",
            "- 绝对阈值在数据集和 ratio 之间产生的接受率仍相差约 7 倍。若目标是稳定控制数量，"
            "下一步更适合使用按 class、按 epoch 的 top-quantile/budget（例如每类只取 top 10% anchors），"
            "而不是继续同时提高两个绝对 threshold。",
        ]
    )
    lines.extend(
        [
            "",
            "## Macro OOF",
            "",
            f"Baseline macro OOF：{macro_baseline * 100:.2f}%。",
            "",
            "| Ratio | Strict macro OOF | Delta vs baseline |",
            "|---|---:|---:|",
        ]
    )
    for ratio in RATIOS.values():
        lines.append(
            f"| {ratio * 100:.0f}% | {macro_strict[ratio] * 100:.2f}% | "
            f"{(macro_strict[ratio] - macro_baseline) * 100:+.2f} pp |"
        )

    lines.extend(["", "## Strict-threshold OOF confusion matrices", ""])
    for dataset in DATASETS:
        lines.extend([f"### {dataset}", ""])
        for condition in CONDITIONS:
            strict = metrics(load_condition(dataset, condition, strict=True))
            lines.extend(
                [
                    f"#### {RATIOS[condition] * 100:.0f}%",
                    "",
                    *matrix_table(strict["confusion"]),
                    "",
                ]
            )
    lines.extend(
        [
            "## Artifacts",
            "",
            f"- CSV: `{csv_path.relative_to(ROOT)}`",
            "- Runs: `context_aware_wl/runs/node_add_hard_negative_strict_e080_w050_*`",
            "- Previous report: `context_aware_wl/NODE_ADDITION_HARD_NEGATIVE_SMALL3_REPORT.md`",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {csv_path}")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
