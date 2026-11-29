# MoleculeNet baseline comparison

本目录是独立的 baseline 实验层；它只读取项目现有数据，所有新增 checkpoint、日志和
表格都写到 `baseline_comparison/artifacts/`，不修改 `molecule_gnn/`、原配置或源 artifact。

## 统一协议

- 数据集：BACE、BBBP、Tox21、ClinTox、HIV、SIDER。
- 划分：复用现有 DeepChem-compatible scaffold 80/10/10 split；所有方法逐样本一致。
- 过滤：`num_atoms <= 100`。ClinTox 另剔除一个官方 GIN 词表无法表示的 dummy atom
  分子；每个 split 的实际数量记录在 `artifacts/prepared/*/manifest.json`。
- 随机性：训练 seeds 42、43、44；报告 test macro ROC-AUC 的 mean ± sample SD。
- 选择：只按 validation macro ROC-AUC 选择 checkpoint，测试集只在选定 checkpoint 上
  评估一次。多任务数据的缺失标签在 loss 和 metric 中均 mask。
- 类别不平衡：PyG baselines 使用训练集自动 `pos_weight`；Chemprop 保留官方默认
  unweighted multitask loss。Chemprop 的 `--class_balance` 是“任一 task 为正即算正样本”的
  molecule sampler，会在 SIDER 等多任务数据上丢弃大部分训练分子，因而不使用。

## 模型条件

| 行名 | 架构/初始化 | 公开实现与权重 |
|---|---|---|
| D-MPNN (Chemprop) | 官方 D-MPNN，scratch | Chemprop v1.7.0 |
| GIN (shared scratch) | 5-layer, 300-d GIN，scratch | AttrMasking/MGSSL 的共同下游架构 |
| AttrMasking | 同一 GIN，公开 masking checkpoint | `pretrain-gnns` |
| MGSSL | 同一 GIN，公开 motif checkpoint | `MGSSL` |
| MolCLR backbone (scratch) | MolCLR GIN + 官方 fine-tuning head，scratch | `MolCLR` |
| MolCLR | 同一架构，公开 contrastive checkpoint | `MolCLR` |
| CCT-Fusion (ours) | 冻结结果，仅用于历史对照 | `paper_assets/results/` 中的审计证据 |

AttrMasking 与 MGSSL 的 scratch 模型逐层相同，因此只运行并展示一个共享 scratch 行。
D-MPNN 是监督式结构 baseline，原方法没有与三种 SSL 方法一一对应的通用预训练
checkpoint，所以不虚构一个“D-MPNN pretrained”条件。预训练效果用三组严格同架构配对
比较：AttrMasking–GIN scratch、MGSSL–GIN scratch、MolCLR–MolCLR scratch。

公开代码固定到以下 commit：

- Chemprop v1 archive: `97c03cb658be4081bbc4e8655e6670eff80d26a4`
- pretrain-gnns: `8b20528a83b8869ce16451305b32c827258d19a3`
- MolCLR: `3d3bc1912be27b0c97435fd9134f4d4c73d4c5ab`
- MGSSL: `b79e7d4e0777566c79ee82c0aaf37666cba164f7`

每个公开 checkpoint 的 SHA-256、载入 tensor 数和参数数都写入每个 run 的
`metrics.json`，且载入后逐 tensor 做 bit-exact 校验。

## 复现

```bash
python baseline_comparison/prepare_data.py

python baseline_comparison/launch.py \
  --models gin_scratch attrmasking mgssl molclr_scratch molclr \
  --datasets bace bbbp tox21 clintox hiv sider \
  --seeds 42 43 44 --gpus 0 1 2 3 4 5 6 7

python baseline_comparison/launch.py \
  --models dmpnn --dmpnn-epochs 30 \
  --datasets bace bbbp tox21 clintox hiv sider \
  --seeds 42 43 44 --gpus 0 1 2 3 4 5 6 7

python baseline_comparison/summarize.py
python baseline_comparison/validate.py --allow-missing-checkpoints
```

发布包保留逐 run 指标、预测、训练历史与预训练权重载入审计，但不重复提交可由上述训练命令
生成的 `best.pt`。完整训练目录中可省略该参数，以同时核验每个 run 的 checkpoint 文件。

`sample_id` 是预测 artifact 中保存的原 packed-dataset row id；该字段特意不使用包含
`index` 的名字，以免触发 PyG batching 的自动 index offset。历史 run 如需迁移，可运行
`python baseline_comparison/repair_prediction_indices.py`；脚本会先逐行验证 test label 顺序，
不匹配时拒绝改写。

PyG baselines 最多训练 100 epochs，minimum 20 epochs、patience 20；优化器参数沿用各
官方 fine-tuning 配置，并与现有项目配置一致使用 A100 `bf16` autocast。D-MPNN 使用
Chemprop 官方默认的 30-epoch Noam schedule 和其原生 FP32 路径。

## 冻结 CCT 对照的过滤口径

发布包中的 CCT-Fusion 汇总已对 test prediction 施加相同的 `<=100` 过滤，并同时保留
原始与过滤后指标。它的冻结源 checkpoint 在原来的、未过滤训练 split 上训练，因此仅作为
历史对照；该范围限制保存在汇总审计文件中，不把它描述成一次重新训练。
