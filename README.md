# ZINC-250K 预训练与六个 MoleculeNet 数据集三模型迁移实验

本项目把 [`molecular_ppgn_functional_groups.md`](molecular_ppgn_functional_groups.md)
中的“全部有序节点对 + 固定官能团传播”模型实现为 `FG-PPGN`，并在同一份
ZINC-250K 数据、同一 scaffold-disjoint 划分上与以下模型比较：

- `PPGN`：与 FG-PPGN 完全相同的 pair backbone，但关闭官能团分支；
- `GIN+RWSE`：带键特征、BatchNorm、残差、FFN、dropout 与 20-step RWSE 的 GIN+。

ZINC-250K 原始数据只有连续的 `logP`、`qed`、`SAS`，没有天然分类标签。本实验
明确构造任务为 **QED >= 0.70** 的二分类，不把该结果冒充为标准 ZINC-12K 回归
benchmark。主指标为 ROC-AUC，同时保存 PR-AUC、F1、balanced accuracy、MCC、
校准误差、逐样本预测、训练历史和最佳/最后权重。

## 文件

- `notebooks/zinc250k_three_models.ipynb`：完整、可执行的实验与分析流程；
- `configs/experiment.json`：唯一实验配置；
- `configs/downstream.json`：BACE、BBBP、Tox21、ClinTox、HIV、SIDER 三 seed 迁移学习配置；
- `scripts/preprocess_zinc250k.py`：RDKit 并行预处理；
- `scripts/preprocess_downstream.py`：下载并按 DeepChem-compatible scaffold split
  预处理六个 MoleculeNet 分类数据集；
- `scripts/train.py`：单模型训练（支持 `torchrun`/DDP）；
- `scripts/train_downstream.py`：单个下游 dataset/model/init/seed 训练；
- `scripts/run_all_experiments.py`：资源探测与三模型顺序调度；
- `scripts/run_downstream_experiments.py`：检查/补齐预训练权重，并把 108 个下游
  run 动态分配到空闲 GPU；
- `scripts/build_report.py`：汇总指标和绘图；
- `scripts/build_downstream_report.py`：生成六行主结果、逐 seed 数值和常见 ML 图；
- `artifacts/`：汇总表、图、逐 run 指标与预测，以及三种源模型的最佳权重；
- `baseline_comparison/`：D-MPNN、AttrMasking、MGSSL 与 MolCLR 的统一比较代码、
  固定上游权重和审计结果；
- `paper_writing copy.md`：论文稿；最终图、协议和表格证据位于 `paper_assets/`；
- `external/`：下载的 PPGN 与 GNN+ 官方仓库快照，仅用于实现溯源。

原始 CSV 缺失时，预处理脚本会从 Chemical VAE 官方仓库下载，并在解析前校验
MD5；外部代码的上游地址与固定 commit 见 `external/SOURCES.md`。

本发布包不包含内部探索工作区、另一份论文草稿 `paper_writing.md`、预处理缓存、
下游 checkpoint、训练日志或 embedding 数组。
这些大文件均可由已提交的原始 CSV、配置和脚本重新生成；论文中引用的最终图表与
聚合证据已单独整理到 `paper_assets/`。

## 运行

```bash
python scripts/preprocess_zinc250k.py --config configs/experiment.json
CUDA_VISIBLE_DEVICES=4,5 torchrun --standalone --nproc_per_node=2 \
  scripts/train.py --config configs/experiment.json --model fg_ppgn
python scripts/run_all_experiments.py --config configs/experiment.json \
  --devices 4,5
python scripts/build_report.py --config configs/experiment.json

# 自动选择空闲 GPU；已有 run 会跳过，未完成 run 会从 last.pt 恢复。
python scripts/run_downstream_experiments.py \
  --config configs/downstream.json --devices auto --wait-for-idle-minutes 120

# 或显式使用指定 GPU。
python scripts/run_downstream_experiments.py \
  --config configs/downstream.json --devices 4,5

# GPU 都繁忙时可利用空闲 CPU cores 跑 12 个独立 run。
python scripts/run_downstream_experiments.py \
  --config configs/downstream.json --devices cpu:12
```

所有训练均可恢复：再次运行时默认读取 `last.pt`。只有 rank 0 写结果文件，DDP
验证时按原始样本 id 去重后计算指标。

下游矩阵为 6 datasets × 3 models × 2 initializations × 3 seeds，共 108 个 run。预训练条件只
载入非 `head.*` backbone 张量，下游分类头重新初始化后端到端微调；scratch 条件
使用完全相同的架构、划分与训练设置。Tox21、ClinTox、SIDER 使用缺失标签 mask，
并以逐任务 ROC-AUC 的 macro average 为主指标。主表位于
`artifacts/downstream/six_performance_comparison.csv`；运行实验后，108 份最佳权重分别生成于
`artifacts/downstream/<dataset>/<model>/<initialization>/seed_<seed>/best.pt`。
