# MoleculeNet 六数据集迁移学习结果

数据集与任务数：BACE (classification) (1 task), BBBP (1 task), Tox21 (12 task), ClinTox (2 task), HIV (1 task), SIDER (27 task)。

主指标为 held-out scaffold test ROC-AUC，报告 3 个训练 seed 的均值 ± 样本标准差；
多任务数据集先逐任务计算 ROC-AUC，再对具有正负两类的任务做宏平均。缺失标签在
loss 和指标中均被 mask。每个模型使用相同划分与优化设置；`Pretrained` 仅载入
ZINC-250K backbone，重新初始化对应维度的分类头，再端到端微调；`Scratch` 从
随机初始化端到端训练。阈值指标的每任务决策阈值只由验证集选择。

| Initialization | Model | BACE (classification) ROC-AUC | BBBP ROC-AUC | Tox21 ROC-AUC | ClinTox ROC-AUC | HIV ROC-AUC | SIDER ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Pretrained | FG-PPGN | 0.8344 ± 0.0098 | 0.6977 ± 0.0156 | 0.7384 ± 0.0083 | 0.8669 ± 0.0284 | 0.6956 ± 0.0115 | 0.5448 ± 0.0146 |
| Pretrained | PPGN | 0.7894 ± 0.0192 | 0.6864 ± 0.0167 | 0.7372 ± 0.0096 | 0.8104 ± 0.0422 | 0.7098 ± 0.0467 | 0.5374 ± 0.0160 |
| Pretrained | GIN+RWSE | 0.8127 ± 0.0225 | 0.7354 ± 0.0015 | 0.7622 ± 0.0080 | 0.8472 ± 0.0115 | 0.7924 ± 0.0122 | 0.6029 ± 0.0164 |
| Scratch | FG-PPGN | 0.7774 ± 0.0046 | 0.6970 ± 0.0329 | 0.7250 ± 0.0070 | 0.8913 ± 0.0198 | 0.6649 ± 0.0227 | 0.5309 ± 0.0406 |
| Scratch | PPGN | 0.7753 ± 0.0036 | 0.7039 ± 0.0100 | 0.7254 ± 0.0110 | 0.8931 ± 0.0045 | 0.7455 ± 0.0072 | 0.5237 ± 0.0209 |
| Scratch | GIN+RWSE | 0.7986 ± 0.0281 | 0.6895 ± 0.0124 | 0.7509 ± 0.0117 | 0.8792 ± 0.0124 | 0.7634 ± 0.0188 | 0.6090 ± 0.0185 |

逐 seed 数值见 `per_seed_results.csv`，逐任务数值见 `per_task_results.csv`，完整
聚合指标见 `aggregated_results.csv`。所有最佳权重位于
`<dataset>/<model>/<initialization>/seed_<seed>/best.pt`，分析图位于 `figures/`。
