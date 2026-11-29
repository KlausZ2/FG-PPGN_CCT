# ZINC-250K 三模型性能结果

任务：QED >= 0.7 二分类；划分：scaffold-disjoint
[0.8, 0.1, 0.1]；测试阈值只从验证集选择。ROC-AUC 与 PR-AUC 的区间为
测试集 500 次 bootstrap 的 95% 区间。

| display_name | roc_auc | pr_auc | f1 | balanced_accuracy | mcc | parameters | best_epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FG-PPGN (ours) | 0.9570 | 0.9739 | 0.9194 | 0.8757 | 0.7642 | 293068 | 28 |
| PPGN | 0.9374 | 0.9606 | 0.9030 | 0.8461 | 0.7120 | 156745 | 30 |
| GIN+RWSE | 0.9956 | 0.9976 | 0.9757 | 0.9623 | 0.9303 | 1044777 | 25 |

详细数值见 `performance_results.csv`；模型权重见各模型目录中的 `best.pt` 与
`last.pt`；逐样本输出见 `test_predictions.csv`；分析图见 `figures/`。
