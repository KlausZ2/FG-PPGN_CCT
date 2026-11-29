from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_ROOT = PROJECT_ROOT / "baseline_comparison" / "artifacts" / "summary"
OUTPUT = PROJECT_ROOT / "notebooks" / "comparison.ipynb"


def conclusion_markdown() -> str:
    aggregate = pd.read_csv(SUMMARY_ROOT / "aggregated_results.csv")
    ranking = pd.read_csv(SUMMARY_ROOT / "model_ranking.csv")
    comparison = pd.read_csv(SUMMARY_ROOT / "ours_vs_best_baseline.csv")
    effects = pd.read_csv(SUMMARY_ROOT / "pretraining_effects.csv")
    best_overall = ranking.iloc[0]
    ours_wins = int((comparison.ours_minus_best_baseline > 0).sum())
    mean_ours_delta = float(comparison.ours_minus_best_baseline.mean())
    effect_means = effects.groupby("pretrained_model").paired_delta_mean.mean().sort_values(ascending=False)
    effect_text = "; ".join(f"{name}: {value:+.4f}" for name, value in effect_means.items())
    return f"""## 结论（由保存的结果生成）

- 按六数据集平均 rank，第一名是 **{best_overall['display']}**（average rank `{best_overall['average_rank']:.3f}`）。
- CCT-Fusion 在 `{ours_wins}/6` 个数据集上高于逐数据集最强的外部 baseline；六任务平均差为 `{mean_ours_delta:+.4f}` ROC-AUC。
- 三组同架构 pretrained − scratch 的跨数据集平均变化为：{effect_text}。

这些是当前固定 split、三个训练 seed 下的描述性结果。`n=3` 不足以把很小的差异解释成普遍显著性；主表因此同时保留逐 seed 标准差和配对的预训练增量。"""


def main() -> None:
    validation = json.loads((SUMMARY_ROOT / "validation.json").read_text(encoding="utf-8"))
    if not validation.get("passed"):
        raise RuntimeError("Refusing to build notebook from failed validation")

    nb = nbf.v4.new_notebook()
    nb.metadata.update(
        {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.9"},
        }
    )
    cells = []
    cells.append(
        nbf.v4.new_markdown_cell(
            """# MoleculeNet baseline comparison

本 notebook 对 **D-MPNN (Chemprop)、AttrMasking、MolCLR、MGSSL** 与冻结的
**CCT-Fusion（ours）** 结果做同数据、同 scaffold split 的比较。
所有表格都从已保存的逐样本预测重新汇总，不录入论文表格中的外部数字。

主指标是 held-out test **macro ROC-AUC**；数值为 seeds 42/43/44 的 mean ± sample SD。"""
        )
    )
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. 实验协议与公平性边界

- 6 个现有 MoleculeNet 分类数据集：BACE、BBBP、Tox21、ClinTox、HIV、SIDER。
- 完全复用项目现有的 DeepChem-compatible scaffold 80/10/10 split；不是 random split，也不是 10-fold CV。
- 所有新 baseline 在 train/valid/test 上统一剔除 `num_atoms > 100` 的分子；缺失标签按 task mask。
- 新 baseline 只用 validation ROC-AUC 选择 checkpoint，test 只在选定模型上评估一次。
- PyG baselines 最多 100 epochs（minimum 20、patience 20）；D-MPNN 沿用 Chemprop
  官方 30-epoch Noam schedule。优化器和 head 学习率采用各公开方法的 fine-tuning 配置；
  PyG 路径与项目配置一致使用 A100 `bf16` autocast，Chemprop 保留其原生 FP32 路径。
- 为对齐 Explore 2，PyG baselines 用 train split 自动计算逐 task `pos_weight`；Chemprop
  保留官方 unweighted multitask loss。Chemprop 的 `class_balance` molecule sampler 在
  SIDER 等多任务数据上不是逐 task weighting，因此没有混用。
- AttrMasking 与 MGSSL 使用相同的 5-layer 300-d GIN 下游架构，所以二者共享一个
  `GIN (shared scratch)` 对照；MolCLR 用自己的 scratch 对照。
- D-MPNN 是监督式结构 baseline，没有与这些 SSL 目标一一对应的原始通用预训练
  checkpoint，因此只列 scratch。把任意别的 D-MPNN foundation model标成它的
  “pretrained 版”会同时改变预训练语料和目标，不是干净消融。
- 按要求，ours 直接取 Explore 2 已保存的模型和预测，再对 test prediction 施加同一
  `<=100` filter。Explore 2 的冻结源 checkpoint 本身是在原未过滤 train split 上训练的，
  并非本轮重新训练；后面单列 filter sensitivity，不隐藏这一点。"""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display, Markdown

ROOT = Path.cwd()
if ROOT.name == 'notebooks':
    ROOT = ROOT.parent
SUMMARY = ROOT / 'baseline_comparison' / 'artifacts' / 'summary'
PREPARED = ROOT / 'baseline_comparison' / 'artifacts' / 'prepared'
OURS = ROOT / 'baseline_comparison' / 'artifacts' / 'ours_explore2_filtered'

aggregate = pd.read_csv(SUMMARY / 'aggregated_results.csv')
per_seed = pd.read_csv(SUMMARY / 'per_seed_results.csv')
effects = pd.read_csv(SUMMARY / 'pretraining_effects.csv')
ranking = pd.read_csv(SUMMARY / 'model_ranking.csv')
ours_vs_best = pd.read_csv(SUMMARY / 'ours_vs_best_baseline.csv')
validation = json.loads((SUMMARY / 'validation.json').read_text())
assert validation['passed']

dataset_order = ['bace', 'bbbp', 'tox21', 'clintox', 'hiv', 'sider']
model_order = [
    'D-MPNN (Chemprop)', 'GIN (shared scratch)', 'AttrMasking', 'MGSSL',
    'MolCLR backbone (scratch)', 'MolCLR', 'GIN+RWSE anchor (Explore 2)',
    'CCT-Fusion (ours)',
]
sns.set_theme(style='whitegrid', context='notebook')
print(f"Mechanical audit: {validation['audited_run_count']} new runs + "
      f"{validation['explore2_row_count']} Explore 2 rows; passed={validation['passed']}")"""
        )
    )
    cells.append(nbf.v4.new_markdown_cell("## 2. 数据过滤与 split 审计"))
    cells.append(
        nbf.v4.new_code_cell(
            """audit_rows = []
for dataset in dataset_order:
    m = json.loads((PREPARED / dataset / 'manifest.json').read_text())
    audit_rows.append({
        'Dataset': dataset.upper(),
        'Original': m['num_original'],
        'Kept': m['num_eligible'],
        'Removed': m['num_removed'],
        'Train / Valid / Test': f"{m['split_counts']['train']} / {m['split_counts']['valid']} / {m['split_counts']['test']}",
        'Nonzero stereo edge directions': m['edge_direction_nonzero_count'],
    })
display(pd.DataFrame(audit_rows).set_index('Dataset'))
display(pd.DataFrame({
    name.upper(): values['scaffold_overlaps']
    for name, values in validation['split_audit'].items()
}).T.rename_axis('Dataset'))"""
        )
    )
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. 模型与预训练来源

| Display row | Pretraining status | Initialization source |
|---|---|---|
| D-MPNN (Chemprop) | Scratch | Official Chemprop v1.7.0 D-MPNN |
| GIN (shared scratch) | Scratch | Shared AttrMasking/MGSSL downstream GIN |
| AttrMasking | Pretrained | Official `pretrain-gnns/chem/model_gin/masking.pth` |
| MGSSL | Pretrained | Official motif-generation checkpoint |
| MolCLR backbone (scratch) | Scratch | MolCLR GIN and fine-tuning head |
| MolCLR | Pretrained | Official PubChem-10M contrastive checkpoint |
| GIN+RWSE anchor / CCT-Fusion | Explore 2 | Existing local checkpoints and predictions |

预训练语料规模和目标并不相同，因此跨方法比较回答“最终方法谁更好”，而
pretrained−scratch 配对才回答“该方法自己的预训练带来多少变化”。"""
        )
    )
    cells.append(nbf.v4.new_markdown_cell("## 4. 主结果"))
    cells.append(
        nbf.v4.new_code_cell(
            """main_table = (aggregate
    .pivot(index='display', columns='dataset', values='formatted')
    .reindex(index=model_order, columns=dataset_order))
mean_table = (aggregate
    .pivot(index='display', columns='dataset', values='test_roc_auc_mean')
    .reindex(index=model_order, columns=dataset_order))
initialization = (aggregate[['display', 'initialization']]
                  .drop_duplicates().set_index('display')['initialization'])
main_table.insert(0, 'Initialization', initialization.reindex(model_order))

def bold_dataset_best(_):
    style = pd.DataFrame('', index=main_table.index, columns=main_table.columns)
    for dataset in dataset_order:
        style.loc[mean_table[dataset].eq(mean_table[dataset].max()), dataset] = 'font-weight: bold'
    return style

display(main_table.style.apply(bold_dataset_best, axis=None).set_caption(
    'Test macro ROC-AUC, mean ± sample SD over seeds 42/43/44; per-dataset best in bold'))"""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """heat = (aggregate.pivot(index='display', columns='dataset', values='test_roc_auc_mean')
        .reindex(index=model_order, columns=dataset_order))
fig, ax = plt.subplots(figsize=(10, 5.8))
sns.heatmap(heat, annot=True, fmt='.3f', cmap='viridis', vmin=0.5, vmax=0.9,
            linewidths=.5, cbar_kws={'label': 'Test macro ROC-AUC'}, ax=ax)
ax.set(xlabel='', ylabel='')
ax.set_title('Same-split comparison (higher is better)')
plt.tight_layout()
plt.show()"""
        )
    )
    cells.append(nbf.v4.new_markdown_cell("## 5. 预训练是否有效：同架构配对"))
    cells.append(
        nbf.v4.new_code_cell(
            """effect_table = effects.copy()
effect_table['paired delta'] = effect_table.apply(
    lambda r: f"{r.paired_delta_mean:+.4f} ± {r.paired_delta_std:.4f}", axis=1)
display(effect_table.pivot(index='pretrained_model', columns='dataset', values='paired delta')
        .reindex(columns=dataset_order))

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, (name, group) in zip(axes, effects.groupby('pretrained_model', sort=False)):
    group = group.set_index('dataset').reindex(dataset_order).reset_index()
    ax.bar(group.dataset, group.paired_delta_mean,
           yerr=group.paired_delta_std, capsize=3, color='#4C78A8')
    ax.axhline(0, color='black', linewidth=1)
    ax.set_title(f'{name} − scratch')
    ax.tick_params(axis='x', rotation=45)
axes[0].set_ylabel('Paired test ROC-AUC delta')
plt.tight_layout()
plt.show()"""
        )
    )
    cells.append(nbf.v4.new_markdown_cell("## 6. Explore 2 方法的分层结果与过滤敏感性"))
    cells.append(
        nbf.v4.new_code_cell(
            """ours_summary = pd.read_csv(OURS / 'summary.csv').set_index('dataset').reindex(dataset_order)
ablation = ours_summary[[
    'student_roc_auc_mean', 'fixed_fusion_roc_auc_mean',
    'no_cl_roc_auc_mean', 'test_roc_auc_mean',
]].rename(columns={
    'student_roc_auc_mean': 'GIN+RWSE anchor',
    'fixed_fusion_roc_auc_mean': 'Fixed fusion',
    'no_cl_roc_auc_mean': 'noCL',
    'test_roc_auc_mean': 'CCT-Fusion',
})
display(ablation.round(6))

sensitivity = ours_summary[[
    'original_roc_auc_mean', 'test_roc_auc_mean',
    'filter_delta_mean', 'removed_test_count'
]].rename(columns={
    'original_roc_auc_mean': 'Original Explore 2',
    'test_roc_auc_mean': 'Filtered test',
    'filter_delta_mean': 'Filtered − original',
    'removed_test_count': 'Removed test molecules',
})
display(sensitivity.round(6))"""
        )
    )
    cells.append(nbf.v4.new_markdown_cell("## 7. Ours 相对逐数据集最强 baseline"))
    cells.append(
        nbf.v4.new_code_cell(
            """display(ours_vs_best.round(6))
colors = np.where(ours_vs_best.ours_minus_best_baseline >= 0, '#59A14F', '#E15759')
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar(ours_vs_best.dataset, ours_vs_best.ours_minus_best_baseline, color=colors)
ax.axhline(0, color='black', linewidth=1)
ax.set_ylabel('CCT-Fusion − best baseline ROC-AUC')
ax.set_xlabel('')
ax.set_title('Per-dataset margin against the strongest comparison row')
plt.tight_layout()
plt.show()"""
        )
    )
    cells.append(nbf.v4.new_markdown_cell("## 8. 跨数据集描述性排名"))
    cells.append(
        nbf.v4.new_code_cell(
            """display(ranking.round({'mean_dataset_roc_auc': 4, 'average_rank': 3}))"""
        )
    )
    cells.append(nbf.v4.new_markdown_cell(conclusion_markdown()))
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 9. 复现、来源与限制

完整命令见 `baseline_comparison/README.md`。机械审计会重新计算每个保存 prediction 的
ROC-AUC，并检查 test index、label、scaffold overlap、checkpoint 初始化、validation-only
选择和冻结预测的提取行数。

官方来源：

- D-MPNN / Chemprop: [chemprop/chemprop](https://github.com/chemprop/chemprop)
- AttrMasking: [Strategies for Pre-training GNNs](https://github.com/snap-stanford/pretrain-gnns)
- MolCLR: [yuyangw/MolCLR](https://github.com/yuyangw/MolCLR)
- MGSSL: [zaixizhang/MGSSL](https://github.com/zaixizhang/MGSSL)
- Ours: frozen CCT-Fusion predictions in the released evidence package

限制：只有一个固定 scaffold split 和三个训练 seeds；预训练方法的语料与目标不同；
CCT-Fusion 需要同时运行 GIN+RWSE 与 FG-PPGN；ours 的 source checkpoint 未按本轮
`<=100` train filter 重训。因而本 notebook 适合作为同仓库、同 held-out split 的 baseline
比较，不应被表述为覆盖所有 MoleculeNet splitting protocols 的最终 benchmark。"""
        )
    )
    nb.cells = cells
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
