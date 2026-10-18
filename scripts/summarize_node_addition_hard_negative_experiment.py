#!/usr/bin/env python3
"""Aggregate the completed Small3 node-addition experiment into CSV/Markdown."""
from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONTEXT_DIR = ROOT / "context_aware_wl"
RUNS_DIR = CONTEXT_DIR / "runs"
DATASETS = ("MUTAG", "PTC_MR", "BZR")
CONDITIONS = ("baseline", "edge05", "edge10", "edge20")


def run_dir(dataset: str, condition: str) -> Path:
    return RUNS_DIR / f"node_add_hard_negative_formal_{dataset.lower()}_{condition}"


def load_row(dataset: str, condition: str) -> dict:
    path = run_dir(dataset, condition) / "context_aware_gnn_rows.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    if len(rows) != 1:
        raise RuntimeError(f"expected one result row in {path}, found {len(rows)}")
    return rows[0]


def divide(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def flatten_result(dataset: str, condition: str, row: dict) -> dict:
    confusion = json.loads(row["confusion_matrix"])
    classes = [int(value) for value in confusion["classes"]]
    matrix = confusion["matrix"]
    total = sum(sum(int(value) for value in line) for line in matrix)
    correct = sum(int(matrix[index][index]) for index in range(len(classes)))
    diagnostics = json.loads(row.get("augmentation_diagnostics") or "{}")
    payload = {
        "dataset": dataset,
        "condition": condition,
        "nominal_edge_ratio": {"baseline": 0.0, "edge05": 0.05, "edge10": 0.10, "edge20": 0.20}[condition],
        "achieved_edge_ratio": diagnostics.get("node_add_hard_negative_actual_edge_ratio", 0.0),
        "fold_test_accuracy_mean": float(row["test_acc_mean"]),
        "fold_test_accuracy_std": float(row["test_acc_std"]),
        "oof_accuracy": divide(correct, total),
        "model": row["model"],
        "epochs": int(row["epochs"]),
        "confusion_matrix": json.dumps(matrix),
        "generated_candidates": diagnostics.get("node_add_hard_negative_generated_count", 0.0),
        "accepted_hard_negatives": diagnostics.get("node_add_hard_negative_selected_count", 0.0),
        "acceptance_rate": diagnostics.get("node_add_hard_negative_acceptance_rate", 0.0),
        "selected_embedding_similarity": diagnostics.get("node_add_hard_negative_embedding_similarity", 0.0),
        "selected_wl_dissimilarity": diagnostics.get("node_add_hard_negative_wl_dissimilarity", 0.0),
        "selected_added_nodes": diagnostics.get("node_add_hard_negative_added_nodes", 0.0),
        "selected_added_edges": diagnostics.get("node_add_hard_negative_added_edges", 0.0),
    }
    for position, label in enumerate(classes):
        payload[f"class_{label}_recall"] = divide(matrix[position][position], sum(matrix[position]))
        payload[f"class_{label}_eligible_exposures"] = diagnostics.get(
            f"node_add_hard_negative_eligible_class_{label}_count", 0.0
        )
        payload[f"class_{label}_accepted_exposures"] = diagnostics.get(
            f"node_add_hard_negative_selected_class_{label}_count", 0.0
        )
    return payload


def informativeness(dataset: str, baseline: dict) -> tuple[list[int], list[list[float]]]:
    metadata_path = Path(baseline["wl_npz"]).with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    scores = [[float(value) for value in row] for row in metadata["class_scalers"]]
    return list(range(len(scores))), scores


def matrix_table(matrix: list[list[int]], classes: list[int]) -> list[str]:
    lines = [
        "| True \\ Pred | " + " | ".join(str(label) for label in classes) + " | Recall |",
        "|---|" + "---:|" * (len(classes) + 1),
    ]
    for position, label in enumerate(classes):
        recall = divide(matrix[position][position], sum(matrix[position]))
        lines.append(
            f"| {label} | "
            + " | ".join(str(int(value)) for value in matrix[position])
            + f" | {recall * 100:.2f}% |"
        )
    return lines


def main() -> None:
    rows: dict[tuple[str, str], dict] = {}
    flat: list[dict] = []
    for dataset in DATASETS:
        for condition in CONDITIONS:
            row = load_row(dataset, condition)
            rows[(dataset, condition)] = row
            flat.append(flatten_result(dataset, condition, row))

    csv_path = CONTEXT_DIR / "node_addition_hard_negative_small3.csv"
    fieldnames: list[str] = []
    for row in flat:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat)

    report_path = CONTEXT_DIR / "NODE_ADDITION_HARD_NEGATIVE_SMALL3_REPORT.md"
    lines = [
        "# 新增节点 hard-negative：Small3 正式实验",
        "",
        "日期：2026-09-10 UTC。",
        "",
        "## 结论",
        "",
        "本实验完整比较当前 CA-GNN baseline 与 5%、10%、20% 三档新增 node-edge 比例。"
        "三个数据集都使用相同 seed、相同五折 nested split 和相同 fold-local validation checkpoint 规则。",
        "",
        "| Dataset | Condition | Achieved edges | Fold test acc | OOF acc | Delta vs baseline |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        baseline_oof = next(item["oof_accuracy"] for item in flat if item["dataset"] == dataset and item["condition"] == "baseline")
        for condition in CONDITIONS:
            item = next(item for item in flat if item["dataset"] == dataset and item["condition"] == condition)
            condition_name = {"baseline": "baseline", "edge05": "5%", "edge10": "10%", "edge20": "20%"}[condition]
            achieved = "--" if condition == "baseline" else f"{item['achieved_edge_ratio'] * 100:.2f}%"
            lines.append(
                f"| {dataset} | {condition_name} | {achieved} | "
                f"{item['fold_test_accuracy_mean'] * 100:.2f} +/- {item['fold_test_accuracy_std'] * 100:.2f} | "
                f"{item['oof_accuracy'] * 100:.2f} | {(item['oof_accuracy'] - baseline_oof) * 100:+.2f} pp |"
            )

    macro_oof = {
        condition: sum(
            item["oof_accuracy"]
            for item in flat
            if item["condition"] == condition
        )
        / len(DATASETS)
        for condition in CONDITIONS
    }
    lines.extend(
        [
            "",
            "### 结果解释",
            "",
            f"- 10% 是单数据集层面最有希望的一档：MUTAG +1.06 pp、PTC_MR +1.45 pp；"
            f"但 BZR -4.44 pp，因此 10% macro OOF 为 {macro_oof['edge10'] * 100:.2f}%，"
            f"仍低于 baseline {macro_oof['baseline'] * 100:.2f}%（{(macro_oof['edge10'] - macro_oof['baseline']) * 100:+.2f} pp）。",
            "- 三档都没有改善 BZR。该数据集只为多数类 class 0 开启 gate；5% 时 class 0 recall 93.10%→97.49%，"
            "但 class 1 recall 59.30%→15.12%，显示类别单边增强造成了明显 decision-boundary 偏移。",
            "- 扰动越强，进入 loss 的比例越低：三个数据集都呈 5% > 10% > 20%。"
            "原因是训练会把已使用候选推远，而更强结构扰动也更难同时满足 embedding-close gate。",
            "- 结论：该方案能在 MUTAG/PTC_MR 的 10% 档产生小幅收益，但当前 class-gated 形式不应作为默认配置；"
            "下一步应加入 class-balanced anchor budget 或对未启用类别施加边界保护。",
        ]
    )

    lines.extend(
        [
            "",
            "## 实现",
            "",
            "1. 每个训练 fold 只用该 fold 的训练图统计 node-label 模板与频率。新增标签按 "
            "`0.8 p(label | graph class) + 0.2 p(label)` 采样；因此该类别训练图中已有的 labels 概率更大。",
            "2. 扰动力度定义为 `新增且至少一端为新节点的无向边数 / 原图无向边数`。边数取最接近的正整数，"
            "每个新增节点至少连接一条边；其余边也只从包含新增节点的 missing pairs 中抽取。",
            "3. 每个 eligible anchor 每次生成 4 个候选。用 terminal-round exact 1-WL count cosine 得到 `s_WL`，"
            "用 projection embedding cosine 得到 `s_GNN`，选择 `argmax(s_GNN - s_WL)`。",
            "4. 只有 `s_GNN >= 0.5` 且 `1-s_WL >= 0.2` 的候选进入 hard-negative loss。"
            "loss 为温度 0.1、cosine negative margin 0.2 的 soft-margin loss，权重固定为 0.05。"
            "候选不获分配分类标签，只在 projection space 中充当负样本。",
            "5. 类别 gate 使用当前 CA-WL bundle 的 `max(class_scaler)`，阈值为 0.05。"
            "候选 embedding 在 dropout 关闭、BatchNorm running state 固定时联合重编码，避免随机 forward 噪声被误判为结构差异。",
            "",
            "## WL-informative 类别 gate",
            "",
            "| Dataset | Class | CA-WL scaler(s) | Max | Enabled |",
            "|---|---:|---|---:|---|",
        ]
    )
    for dataset in DATASETS:
        classes, scores = informativeness(dataset, rows[(dataset, "baseline")])
        for label, score_row in zip(classes, scores):
            score_text = ", ".join(f"{value:.4f}" for value in score_row)
            maximum = max(score_row)
            lines.append(
                f"| {dataset} | {label} | {score_text} | {maximum:.4f} | {'yes' if maximum >= 0.05 else 'no'} |"
            )

    lines.extend(
        [
            "",
            "## Mining diagnostics",
            "",
            "以下相似度是各 fold 最后 epoch 中每个 anchor 的 top-ranked 候选均值（包含随后被阈值拒绝者）；"
            "candidate/accepted counts 是五折全部 epoch 的精确累计 exposure 数。",
            "",
            "| Dataset | Ratio | Generated | Accepted | Accept rate | Top s_GNN | Top 1-s_WL | Added nodes | Added edges |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in flat:
        if item["condition"] == "baseline":
            continue
        lines.append(
            f"| {item['dataset']} | {item['nominal_edge_ratio'] * 100:.0f}% | "
            f"{int(item['generated_candidates']):,} | {int(item['accepted_hard_negatives']):,} | "
            f"{item['acceptance_rate'] * 100:.2f}% | {item['selected_embedding_similarity']:.3f} | "
            f"{item['selected_wl_dissimilarity']:.3f} | {item['selected_added_nodes']:.2f} | "
            f"{item['selected_added_edges']:.2f} |"
        )

    lines.extend(["", "## OOF confusion matrices", ""])
    for dataset in DATASETS:
        lines.extend([f"### {dataset}", ""])
        for condition in CONDITIONS:
            row = rows[(dataset, condition)]
            confusion = json.loads(row["confusion_matrix"])
            label = {"baseline": "Before / baseline", "edge05": "After / 5%", "edge10": "After / 10%", "edge20": "After / 20%"}[condition]
            lines.extend([f"#### {label}", "", *matrix_table(confusion["matrix"], confusion["classes"]), ""])

    lines.extend(
        [
            "## Protocol 与限制",
            "",
            "- 数据集/模型/epoch cap：MUTAG/DGCNN/50，PTC_MR/DGCNN/60，BZR/GINE/100。",
            "- 五折测试 predictions 合并成 OOF confusion matrix；每张原始图只在 test 中出现一次。",
            "- 这是一个固定 seed 的 paired first-pass experiment，没有进行多 seed 显著性检验。",
            "- 极小图无法精确实现 5%：至少新增一条边，所以 PTC_MR 5% 档的 achieved ratio 会明显高于 nominal ratio。",
            "- `s_GNN` 是训练结束时 top-ranked 候选（含 rejected）的均值；hard-negative loss 会主动把 accepted 候选相似度降低，"
            "所以该均值可能低于 0.5，也不能用它反推候选刚开始有多 hard。真正进入 loss 的 exposure 全部满足 `s_GNN >= 0.5`。",
            "",
            "## Reproduce",
            "",
            "单个条件的命令如下；省略 `--edge-ratio` 即 baseline。",
            "",
            "```bash",
            "CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/run_node_addition_hard_negative_experiment.py \\",
            "  --dataset MUTAG --edge-ratio 0.10 \\",
            "  --run-name node_add_hard_negative_formal_mutag_edge10",
            ".venv/bin/python scripts/summarize_node_addition_hard_negative_experiment.py",
            "```",
            "",
            "## Artifacts",
            "",
            f"- Machine-readable summary: `{csv_path.relative_to(ROOT)}`",
            "- Per-condition rows, learning curves and OOF predictions: `context_aware_wl/runs/node_add_hard_negative_formal_*`",
            "- Candidate generator/loss: `scripts/node_addition_hard_negatives.py`",
            "- Reproduction driver: `scripts/run_node_addition_hard_negative_experiment.py`",
            "- Regression tests: `tests/test_node_addition_hard_negatives.py`",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {csv_path}")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
