#!/usr/bin/env python3
"""Write the canonical hyperparameter tables for the unified PPMI experiment."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASETS = [
    "MUTAG",
    "PTC_MR",
    "ENZYMES",
    "IMDB-BINARY",
    "COX2",
    "PROTEINS",
    "NCI1",
]
PROFILE_DATE = "2026-10-16"
PROFILE_NAME = "ppmi_ca_sep_sigmoid_20261016"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def show(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, dict)):
        return json.dumps(value, separators=(",", ":"))
    return str(value)


def display_path(path: Path) -> str:
    """Prefer repository-relative source paths without rejecting custom inputs."""
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/ppmi_gin_learned_all7.csv",
    )
    parser.add_argument(
        "--run-args",
        type=Path,
        default=ROOT
        / "context_aware_wl/runs/ppmi_ca_sep_sigmoid_20261016_mutag_new/run_args.json",
    )
    parser.add_argument(
        "--negative-config",
        type=Path,
        default=ROOT / "configs/ca_gnn_genaug_negative.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "context_aware_wl/ppmi_gin_learned_genneg_analysis",
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=ROOT / "context_aware_wl/PPMI_CONTEXT_HYPERPARAMETERS.md",
    )
    args = parser.parse_args()

    configs = read_csv(args.config)
    if [row["dataset"] for row in configs] != DATASETS:
        raise RuntimeError(
            f"{args.config} must contain exactly the fixed datasets in order: {DATASETS}"
        )
    if any(row["best_model"] != "gin" for row in configs):
        raise RuntimeError("every standardized backbone must be gin")
    if any(row["fusion"] != "ca_sep" for row in configs):
        raise RuntimeError("every standardized fusion must be ca_sep")

    run = json.loads(args.run_args.read_text(encoding="utf-8"))
    negative = json.loads(args.negative_config.read_text(encoding="utf-8"))
    if set(negative) < set(DATASETS):
        raise RuntimeError(f"missing per-dataset negative settings in {args.negative_config}")

    shared: list[dict[str, object]] = []

    def hp(group: str, name: str, value: object, scope: str, note: str) -> None:
        if not note.strip():
            raise ValueError(f"missing explanation for active hyperparameter {name!r}")
        shared.append(
            {
                "group": group,
                "hyperparameter": name,
                "value": show(value),
                "scope": scope,
                "note": note,
            }
        )

    for name, scope, note in [
        ("seed", "全部运行", "全局随机种子；第 f 折实际使用 seed + f。"),
        ("cv_protocol", "评估", "nested 表示第 f 折测试、第 f+1 折验证、其余三折训练。"),
        ("cv_folds", "评估", "外层交叉验证折数；最终汇总五个测试折。"),
        ("epochs", "下游 GNN", "每折训练轮数；所有 50 轮都会执行。"),
        ("early_stopping_patience", "下游 GNN", "早停耐心值；0 表示禁用早停，报告验证准确率最佳轮。"),
    ]:
        hp("evaluation", name, run[name], scope, note)

    hp("architecture", "backbone", "GIN", "全部数据集", "图编码器类型；所有数据集固定为 GIN。")
    hp(
        "architecture",
        "fusion",
        "ca_sep",
        "全部数据集",
        "1-WL 与 2-WL context kernels 分开计算 order-wise contrastive loss；不使用 affinity MLP。",
    )
    hp(
        "architecture",
        "learn_order_scalars",
        True,
        "每个 dataset model 的 1-WL / 2-WL loss aggregation",
        "每个 dataset 独立训练两个 WL-order logits，并以 element-wise sigmoid 得到两个取值在 [0,1] 的 scalars；两者没有 sum-to-one constraint，不同 dataset 不共享参数。",
    )
    hp(
        "architecture",
        "order_scalar_initialization",
        [0.5, 0.5],
        "每个 dataset model 的 1-WL / 2-WL loss aggregation",
        "两个 logits 初始化为 0，因此训练开始时 1-WL 与 2-WL scalars 均为 0.5；这不是训练后的最终值。",
    )
    hp("architecture", "batch_size", run["batch_size"], "下游 GNN", "每次优化读取的图数量。")
    hp(
        "architecture",
        "projection_dim",
        run["projection_dim"],
        "对比学习投影头",
        "GIN 图表示映射到对比学习空间后的维度。",
    )
    hp(
        "architecture",
        "feature_policy",
        run["feature_policy"],
        "节点输入特征",
        "按 GIN 论文规则选择节点标签/属性；缺失标签时使用度特征。",
    )
    hp(
        "architecture",
        "degree_cap",
        run["degree_cap"],
        "节点特征预处理",
        "构造度 one-hot 特征时的最大度桶，超过该值的度截断到此桶。",
    )
    hp(
        "architecture",
        "node_label_mask_scope",
        run["node_label_mask_scope"],
        "WL 与 GIN 输入",
        "both 表示数据集表中的随机 mask 同时作用于 WL 颜色和 GIN 节点标签。",
    )

    hp("optimization", "optimizer", "Adam", "downstream GNN + learned order scalars", "训练 GIN 与 WL-order scalar parameters 使用的 optimizer。")
    hp("optimization", "lr", run["lr"], "downstream GNN + learned order scalars", "Adam initial learning rate。")
    hp("optimization", "weight_decay", run["weight_decay"], "downstream GNN + learned order scalars", "Adam L2 weight decay；0 表示不使用。")

    # A StepLR change after epoch 50 cannot affect a run that ends at epoch 50.
    hp(
        "contrastive",
        "contrastive_weight",
        run["contrastive_weight"],
        "总训练目标",
        "CA 对比损失在总损失中的系数：L = CE + contrastive_weight × L_CA + node_add_weight × L_node_add。",
    )
    hp(
        "contrastive",
        "contrastive_tau",
        run["contrastive_tau"],
        "InfoNCE",
        "图表示余弦相似度 logits 的温度；越小越强调最相似的图对。",
    )
    hp(
        "contrastive",
        "wl_tau",
        run["wl_tau"],
        "positive-pair target distribution",
        "把每一阶 WL similarity 转成 positive-pair weights 时使用的 temperature：exp(K_o / wl_tau)。",
    )
    hp(
        "contrastive",
        "hard_quantile",
        run["hard_quantile"],
        "cross-class hard-pair threshold",
        "按 class 与 WL order 计算 cross-class affinity threshold 时使用的 quantile。",
    )
    hp(
        "contrastive",
        "hard_logit_boost",
        run["hard_logit_boost"],
        "InfoNCE negatives",
        "对超过 hard threshold 的 cross-class pair 增加的 logit 强度，使其受到更强排斥。",
    )
    hp(
        "contrastive",
        "hard_margin",
        run["hard_margin"],
        "跨类别高-affinity 图对",
        "hard-margin 惩罚中的目标余弦上界；损失为 ReLU(cosine - margin)^2。",
    )
    hp(
        "contrastive",
        "hard_margin_weight",
        run["hard_margin_weight"],
        "CA 对比损失内部",
        "hard-margin 项相对于 InfoNCE 项的系数。",
    )

    for name, value, scope, note in [
        ("context_dim", run["context_dim"], "1-WL 与 2-WL 颜色", "每个 WL 颜色的上下文嵌入维度。"),
        ("context_alpha", run["context_alpha"], "context kernel", "最终 context 相似度的缩放系数，缩放后截断到 [0,1]。"),
        ("color_pair_kernel", run["color_pair_kernel"], "图级 context kernel", "graph_sum 表示先加权汇总颜色 token，再计算图表示余弦相似度。"),
        ("wl2_mode", run["wl2_mode"], "2-WL 构造", "exact 表示使用真正的节点对 2-WL，而不是可扩展的第二个 1-WL context bank。"),
        ("context_base_mode", "cooccur", "颜色预训练", "基础颜色目标使用同图共现；PPMI treatment 只改变正颜色对的权重。"),
        ("context_weight", 0.5, "颜色 token", "图内其他颜色的上下文向量在 token 表示中的系数。"),
        ("scalar_weight", 0.1, "颜色 token", "WL 轮次、计数、占比、IDF 和图质量等标量特征投影的系数。"),
        ("use_idf", False, "颜色汇总", "是否用 IDF 重新加权颜色计数；false 表示不使用。"),
        ("count_power", 1.0, "颜色汇总", "颜色计数聚合前的幂指数；1.0 表示保留原始计数。"),
        ("similarity_scale", "cosine01", "context kernel", "把余弦相似度映射到 [0,1] 的缩放方式。"),
    ]:
        hp("color context", name, value, scope, note)

    hp("color pretrain", "optimizer", "AdamW", "1-WL 与 2-WL 颜色嵌入", "颜色上下文预训练使用的优化器。")
    for name, note in [
        ("soft_wl_epochs", "颜色嵌入预训练轮数。"),
        ("soft_wl_samples_per_graph", "每个 eligible 图、每轮抽取的原始正颜色对候选数。"),
        ("soft_wl_negatives", "每个正颜色对对应的 SGNS 负颜色采样数。"),
        ("soft_wl_batch_size", "颜色对预训练的最大 mini-batch 大小。"),
        ("soft_wl_lr", "AdamW 的颜色嵌入学习率。"),
        ("soft_wl_temperature", "颜色对相似度 logits 的温度。"),
        ("soft_wl_weight_decay", "颜色嵌入 AdamW 的权重衰减。"),
        ("soft_wl_init_mode", "颜色嵌入初始化方式；normal 表示正态随机初始化。"),
    ]:
        hp("color pretrain", name, run[name], "1-WL 与 2-WL", note)
    hp(
        "color pretrain",
        "negative_distribution_power",
        0.75,
        "SGNS 负采样",
        "颜色频率分布的幂指数；负颜色按 frequency^0.75 采样。",
    )

    hp(
        "PPMI",
        "base_objective",
        run["base_objective"],
        "PPMI treatment arm",
        "颜色对预训练目标；ppmi 表示按正 PPMI 强度加权正颜色对。配对的对照实验使用 cooccur，其余设置保持一致。",
    )
    hp(
        "PPMI",
        "positive_pair_mode",
        run["positive_pair_mode"],
        "PPMI 正颜色对",
        "sampled 表示每个 eligible 图、每轮抽样颜色对，再仅保留 PPMI>0 的正对；不是 exhaustive 全量枚举。",
    )
    hp(
        "PPMI",
        "ppmi_power",
        run["ppmi_power"],
        "正颜色对权重",
        "正样本权重中的 PPMI 指数：weight = cooccurrence × PPMI^ppmi_power。",
    )

    hp(
        "semantic negative sampling",
        "scheme",
        "contextual_infonce_lcb_sparse_consistent",
        "全部数据集",
        "按 positive-pair affinity 的 lower confidence bound (LCB) 选择 safe semi-hard negatives，并用同一 importance 同时加权 InfoNCE 和 hard-margin。",
    )
    for name, note in [
        ("semantic_negative_k", "每个 anchor 最多选择的 semantic negative 数量。"),
        ("semantic_negative_bandwidth", "LCB boundary 下方的 candidate-affinity interval width。"),
        ("semantic_negative_std_scale", "计算 LCB boundary 时 positive-pair affinity standard deviation 的 multiplier。"),
        ("semantic_negative_min_gap", "LCB boundary 与 positive-pair affinity distribution 之间额外保留的 safety gap。"),
    ]:
        hp("semantic negative sampling", name, run[name], "全部数据集", note)
    hp(
        "semantic negative sampling",
        "semantic_negative_mix",
        "按数据集设置",
        "见数据集表",
        "ordinary-negative weights 与 LCB-focused weights 的 interpolation coefficient m；0 为 ordinary InfoNCE，1 为最大程度聚焦 selected negatives。",
    )

    hp(
        "generative negative sampling",
        "scheme",
        "node_addition_hard_negative",
        "全部数据集",
        "向原图添加带标签节点生成候选，并只保留 GNN 表示相近但 WL 结构差异足够大的候选作为负样本。",
    )
    for name, note in [
        ("node_add_hard_negative_weight", "node-add 生成负样本损失在总训练目标中的系数。"),
        ("node_add_candidates", "每个 eligible anchor 原图生成的扰动候选数量。"),
        ("node_add_edge_ratio", "新增节点相关无向边数相对于原图边数的目标比例。"),
        ("node_add_class_label_bias", "新增节点标签从 anchor 类条件分布采样的比例；剩余部分来自全局分布。"),
        ("node_add_informative_threshold", "anchor 类的 WL 可分性至少达到该值才允许生成候选。"),
        ("node_add_wl_iterations", "候选筛选时精确 1-WL 的迭代轮数。"),
        ("node_add_wl2_iterations", "候选筛选时精确 2-WL 的迭代轮数。"),
        ("node_add_max_wl_candidates_per_anchor", "每个 anchor 最多执行完整 1-WL/2-WL 检查的候选数；未检查候选不能入选。"),
        ("node_add_min_embedding_similarity", "候选与原图的 GNN 表示余弦相似度下限。"),
        ("node_add_min_wl_dissimilarity", "候选与原图的联合 WL 差异 1-s_WL 下限。"),
        ("node_add_negative_margin", "生成负样本 softplus 排斥损失中的余弦 margin。"),
        ("node_add_temperature", "生成负样本 softplus 排斥损失的温度。"),
        ("node_add_validation_gradient_alignment", "是否用验证集分类梯度过滤会与验证目标严重冲突的候选。"),
        ("node_add_validation_gradient_threshold", "候选损失梯度与验证 CE 梯度的最小余弦值；低于该值则拒绝。"),
        ("node_add_validation_gradient_scope", "计算梯度一致性时使用的参数范围；encoder 表示整个图编码器。"),
    ]:
        hp("generative negative sampling", name, run[name], "全部数据集", note)
    hp(
        "generative negative sampling",
        "node_add_max_wl_anchors_per_batch",
        "按数据集设置",
        "见数据集表",
        "每个 mini-batch 最多执行完整 WL 候选检查的 anchor 原图数；0 表示不设上限，不是关闭。",
    )

    per_dataset: list[dict[str, object]] = []
    for row in configs:
        dataset = row["dataset"]
        resolved_pooling = "mean" if dataset == "IMDB-BINARY" else "add"
        per_dataset.append(
            {
                "dataset": dataset,
                "hidden_dim": row["hidden_dim"],
                "num_layers": row["num_layers"],
                "dropout": row["dropout"],
                "pooling": resolved_pooling,
                "h1": row["h1"],
                "h2": row["h2"],
                "wl2_pair_mode": row["wl2_pair_mode"],
                "random_mask": row["mask"],
                "s_1wl": "trainable (init 0.5)",
                "s_2wl": "trainable (init 0.5)",
                "semantic_negative_mix": negative[dataset]["semantic_negative_mix"],
                "node_add_max_wl_anchors_per_batch": negative[dataset][
                    "node_add_max_wl_anchors_per_batch"
                ],
            }
        )

    write_csv(args.out_dir / "active_hyperparameters.csv", shared)
    write_csv(args.out_dir / "per_dataset_hyperparameters.csv", per_dataset)

    lines = [
        "## 当前实际生效的超参数",
        "",
        f"**配置版本：** `{PROFILE_NAME}`（{PROFILE_DATE}）",
        "",
        f"**核对来源：** `{display_path(args.config)}`、"
        f"`{display_path(args.negative_config)}`、"
        f"`{display_path(args.run_args)}` 以及当前训练代码。",
        "",
        "适用数据集为 `MUTAG / PTC_MR / ENZYMES / IMDB-BINARY / COX2 / PROTEINS / NCI1`，"
        "全部使用 `GIN + ca_sep`，并启用 learned 1-WL/2-WL scalars。本页只列当前执行路径中会影响训练或评估的设置；"
        "旧搜索遗留但在当前路径中不生效的字段已删除。这里记录的是七数据集统一配置，不表示七个数据集的最新运行都已经完成。",
        "",
        "### 先说明 1-WL / 2-WL 如何进入模型",
        "",
        "`ca_sep` 保持 `K_1WL` 与 `K_2WL` 两个 context kernels 分离，分别计算 order-wise InfoNCE "
        "和 hard-margin terms；它不使用 affinity MLP。",
        "",
        "模型训练两个 logits `theta_1/theta_2`，并计算：",
        "",
        "```text",
        "s_1WL = sigmoid(theta_1),  s_2WL = sigmoid(theta_2)",
        "0 <= s_1WL <= 1,  0 <= s_2WL <= 1;  s_1WL + s_2WL is unconstrained",
        "L_CA = weighted_order_aggregation(s_1WL * L_1WL, s_2WL * L_2WL)",
        "```",
        "",
        "每个 dataset 的训练任务都会创建自己的一对 `theta_1/theta_2`，不同 dataset 之间不共享。"
        "这两个 scalars 直接控制 1-WL/2-WL order-wise loss 的相对权重，不再乘 class-specific scalers。"
        "两个 logits 初始为 0，所以初始 scalars 为 `0.5/0.5`；它们与 GIN 一起由 Adam 和 backprop 更新。",
        "",
        "5-fold CV 中每个 fold 必须独立训练模型，因此会得到 5 对 scalars；结果记录各 fold 在 "
        "best validation epoch 的 `learned_order_weights_per_fold`，以及作为 dataset-level "
        "summary 的 `learned_1wl_scalar_mean`、`learned_2wl_scalar_mean` 和 "
        "`learned_order_weights_mean`。",
        "",
        "node-add candidate selection 使用当前两个 learned scalars 的 detached snapshot 来合并 "
        "1-WL/2-WL similarity，保证 selection 与主 loss 的当前权重一致；离散 selection 本身不反向传播。",
        "",
        "旧 profile 中的 `weight_1wl`、`hard_blend`、`gamma` 对纯 `ca_sep` 路径都不生效，"
        "因此不再放进 active hyperparameter table。",
        "",
        "### 共享设置",
        "",
        "| 类别 | 超参数 | 当前值 | 作用范围 | 说明 |",
        "|---|---|---|---|---|",
    ]
    for row in shared:
        lines.append(
            f"| {row['group']} | `{row['hyperparameter']}` | `{row['value']}` | "
            f"{row['scope']} | {row['note']} |"
        )
    lines.extend(
        [
            "",
            "### PPMI 固定定义（不是额外可调超参数）",
            "",
            "PPMI 使用 `max(log2(C_ij * G / (C_i * C_j)), 0)`，其中 `C_ij` 是颜色对共现质量、"
            "`C_i/C_j` 是边缘质量、`G` 是总质量。正颜色对权重为 "
            "`C_ij * PPMI_ij ** ppmi_power`；joint 与 marginal 统计对每个 eligible graph "
            "赋予相同总质量，并且只统计不同颜色之间的条件关系。",
            "",
            "语义负样本的安全上界为 "
            "`boundary = mean_positive_affinity - std_scale * std_positive_affinity - min_gap`；"
            "候选区间为 `[boundary - bandwidth, boundary]`，从中最多选择 `k` 个最接近上界的负样本。"
            "最终权重为 `importance = (1-m) + m*focused`。",
            "",
            "### 各数据集设置",
            "",
            "| 数据集 | hidden_dim | num_layers | dropout | pooling | h1 | h2 | wl2_pair_mode | random_mask | s_1WL | s_2WL | semantic_negative_mix m | max node-add anchors/batch |",
            "|---|---:|---:|---:|---|---:|---:|---|---|---|---|---:|---:|",
        ]
    )
    for row in per_dataset:
        lines.append(
            f"| {row['dataset']} | {row['hidden_dim']} | {row['num_layers']} | "
            f"{row['dropout']} | {row['pooling']} | {row['h1']} | {row['h2']} | "
            f"{row['wl2_pair_mode']} | `{row['random_mask']}` | {row['s_1wl']} | {row['s_2wl']} | "
            f"{row['semantic_negative_mix']} | "
            f"{row['node_add_max_wl_anchors_per_batch']} |"
        )
    lines.extend(
        [
            "",
            "#### 数据集表各列说明",
            "",
            "| 列名 | 说明 |",
            "|---|---|",
            "| `hidden_dim` | GIN 每层节点表示和最终图表示使用的隐藏维度。 |",
            "| `num_layers` | GIN 消息传递层数。 |",
            "| `dropout` | GIN 分类路径使用的 dropout 概率。 |",
            "| `pooling` | 把节点表示汇总成图表示的方法；`add` 为求和，`mean` 为均值。 |",
            "| `h1` | 构造 1-WL 颜色时执行的 refinement 轮数。 |",
            "| `h2` | 构造 2-WL 节点对颜色时执行的 refinement 轮数。 |",
            "| `wl2_pair_mode` | 2-WL 节点对是否区分顺序；`ordered` 区分 `(u,v)` 与 `(v,u)`，`unordered` 不区分。 |",
            "| `random_mask` | 被随机遮蔽的节点标签 ID；`[]` 表示不遮蔽。mask 同时作用于 WL 和 GIN 输入。 |",
            "| `s_1WL` | 当前 dataset model 的 trainable 1-WL scalar；每 fold 从 0.5 初始化并由 backprop 学习。 |",
            "| `s_2WL` | 当前 dataset model 的 trainable 2-WL scalar；每 fold 从 0.5 初始化并由 backprop 学习。两个 scalars 各自在 `[0,1]`，但相加不必等于 1。 |",
            "| `semantic_negative_mix m` | 普通 InfoNCE 负样本权重与 LCB 筛选权重的插值系数；0 为普通 InfoNCE，1 为最大聚焦。 |",
            "| `max node-add anchors/batch` | 每个 mini-batch 最多对多少个 eligible 原图执行完整 1-WL/2-WL 候选检查；0 表示不设上限，不是关闭。 |",
            "",
            "node-add 每个 eligible anchor 会生成 `node_add_candidates=4` 个候选，但最多只对 "
            "`node_add_max_wl_candidates_per_anchor=1` 个候选执行完整 WL 检查。未检查或未通过全部 "
            "embedding、WL 差异及验证梯度门槛的候选不会产生生成负样本损失。",
            "",
            "机器可读表：`ppmi_gin_learned_genneg_analysis/active_hyperparameters.csv` 和 "
            "`ppmi_gin_learned_genneg_analysis/per_dataset_hyperparameters.csv`。原始数据集 profile："
            "`configs/ppmi_gin_learned_all7.csv`。文件名为 compatibility name；profile 内七个 fusion "
            "均为 `ca_sep`，旧的 `weight_1wl/hard_blend/gamma` columns 已删除。",
            "",
            "### 未列入表格的兼容字段",
            "",
            "以下字段虽然仍可能出现在通用 runner 或 CSV 中，但不属于本配置的实际超参数："
            "`sortpool_k`（GIN 不使用 SortPool）、`gat_heads`（只供 GAT 使用）、"
            "`affinity_*`（`ca_sep` 不使用 affinity MLP）、`train_ratio/val_ratio/splits`（nested 5-fold 路径不使用）、"
            "`ppmi_threshold`（仅 exhaustive 模式生效，当前为 sampled）、以及其他未启用 negative scheme 的参数。"
            "`lr_decay_step=50` 在总计 50 epochs 的设置下只会在训练结束后触发，因此不会改变任何已报告 epoch。",
        ]
    )
    markdown = "\n".join(lines) + "\n"
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text("# 统一 GIN PPMI 实验超参数\n\n" + markdown, encoding="utf-8")

    print(args.markdown)
    print(args.out_dir / "active_hyperparameters.csv")
    print(args.out_dir / "per_dataset_hyperparameters.csv")


if __name__ == "__main__":
    main()
