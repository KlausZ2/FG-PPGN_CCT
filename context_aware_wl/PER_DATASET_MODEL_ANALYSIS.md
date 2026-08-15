# 各数据集最优模型与 Context-Aware 模型分析

日期：2026-08-09 UTC。

## 先看结论表

这里的“我们的模型”严格只指 `CA-GNN/NegAug`、`CA-MLP` 和
`CA-SVM`。表中是当前仓库里**实际跑出的普通 accuracy**；“公平
CA-SVM”指每个外层 fold 只根据 validation 选择配置的重跑结果。由于
不同模型的评估协议仍不完全相同，“观测第一”不等于已经证明统计显著第一。

| 数据集 | 图数/类别 | 观测最优 | CA-SVM（公平） | CA-GNN/NegAug | CA-MLP | 最强非 CA | 可以多肯定地解释 |
|---|---:|---|---:|---:|---:|---|---|
| MUTAG | 188/2 | GraphCL 0.8936 | 0.8407 +/- 0.0572 | 0.8718 +/- 0.0673 | 0.8508 +/- 0.0553 | GraphCL 0.8936 | 低：差值小、样本极少、GraphCL 无方差且协议不同 |
| PTC_MR | 344/2 | CA-GNN/NegAug 0.6425 | 0.5900 +/- 0.0475 | **0.6425 +/- 0.0568** | 0.6343 +/- 0.0555 | SimGRACE 0.6248 | 低：CA-GNN 与 CA-MLP 仅差 0.0082；NegAug 增益仅 0.0031 |
| ENZYMES | 600/6 | CA-SVM 0.5367 | **0.5367 +/- 0.0352** | 0.4267 +/- 0.0546 | 0.4717 +/- 0.0314 | WLCL 0.3267 +/- 0.0335 | 中：领先较大且六类平衡，但 CA-SVM 仍有 transductive 构造和搜索空间复用 |
| IMDB-BINARY | 1000/2 | CA-GNN/NegAug 0.7530 | 0.7180 +/- 0.0314 | **0.7530 +/- 0.0424** | 0.7310 +/- 0.0180 | WLCL 0.7510 +/- 0.0275 | 很低：与 WLCL 只差 0.0020，实质上应视为并列 |
| BZR | 405/2 | CA-SVM 0.8814 | **0.8814 +/- 0.0203** | 0.8642 +/- 0.0351 | 0.8568 +/- 0.0262 | DGK+SVM 0.8495 +/- 0.0257 | 中低：类别 319:86，accuracy 受多数类影响；区间重叠 |
| COX2 | 467/2 | CA-GNN/NegAug 0.8160 | 0.8137 +/- 0.0184 | **0.8160 +/- 0.0352** | 0.7752 +/- 0.0177 | WLCL 0.8009 +/- 0.0192 | 很低：CA-GNN 与 CA-SVM 只差 0.0023，且多数类 accuracy 已有 0.7816 |
| DHFR | 756/2 | CA-SVM 0.8214 | **0.8214 +/- 0.0231** | 0.7963 +/- 0.0285 | 0.8096 +/- 0.0266 | DGK+SVM 0.8148 +/- 0.0321 | 低：前三差距远小于 fold 波动，不能排出稳定名次 |

完整宽表见
[`ALL_MODEL_PERFORMANCE_TABLE.md`](ALL_MODEL_PERFORMANCE_TABLE.md)，诊断性消融和逐类统计见
[`dataset_diagnostic_ablation/DATASET_DIAGNOSTIC_ABLATION.md`](dataset_diagnostic_ablation/DATASET_DIAGNOSTIC_ABLATION.md)。

## 先说明会改变结论可信度的评估问题

这部分比对某个小数点差值作模型故事更重要。

| 方法 | 当前选择/训练方式 | 对结论的影响 |
|---|---|---|
| 公平 CA-SVM | 外层五折；每折只看 validation 从 576--2592 个候选中选配置，再测一次 test | 三个 CA 方法里最接近公平比较；但 WL 字典、IDF、共现统计用到了所有图的**无标签结构**，属于 transductive preprocessing；候选的 `h`/mask 还部分来自旧搜索结果 |
| CA-GNN/NegAug | epoch 由 validation 选，但最终 backbone、fusion、mask、refinement 等是跨大量运行按 test mean 汇总；`compute_class_scalers` 和 `compute_hard_threshold` 更在外层 CV 前用全体标签计算 | 存在 test-set model selection，且训练辅助量直接看到了 test-fold 标签。现有分数适合作探索结果，不足以作为无泄漏最终结论 |
| CA-MLP | fold 内 scaler 与 early stopping 合理；但 WL/context/KMeans 在全数据上建立，最终又从约 126 个 recipe/config 行按 test mean 选最好 | 有 transductive preprocessing 和明显的 test-set selection bias；最好 recipe 的提升可能被高估 |
| Classic GNN | 固定超参数，旋转 train/validation/test 五折，validation early stopping | 相对干净，但并未得到与 CA 方法同等规模的调参预算 |
| GraphCL/HTML/SimGRACE | 仓库中的 official-style 单次汇总，未解析出 std；GraphCL 实际日志为 20 epochs，目录名却写 50ep | 与五折均值不能作显著性比较；MUTAG 的 GraphCL 第一尤其不能仅凭 0.0218 差值定论 |

所以本文用三档措辞：

- **有直接证据**：当前结果、同 backbone 对照或新消融确实支持；
- **较合理机制**：模型和数据相容，但尚未被隔离变量实验验证；
- **无法肯定**：方差、泄漏、协议或缺失特征使现有证据不足。

## 实际输入数据，而不是数据集名字暗示的数据

统计来自本仓库加载后的 PyG `TUDataset` 对象。分子图的 edge 数按无向边计；
`cycle rank = E - V + components`。

| 数据集 | 现实任务 | 类别数量 | 平均节点/边 | 实际可见信息及重要缺失 |
|---|---|---:|---:|---|
| MUTAG | 芳香族/杂芳香族硝基化合物的细菌致突变性 | 63/125 | 17.93/19.79 | 7 类原子标签、4 类键标签；但三个 CA 路径的 WL 表示均未使用 edge label |
| PTC_MR | 化合物对雄性大鼠的致癌性 | 192/152 | 14.29/14.69 | 18 类原子标签、4 类键标签；CA 的 WL 路径仍忽略键类型 |
| ENZYMES | 蛋白质三级结构图的六个顶层酶功能类别 | 每类 100 | 32.63/62.14 | 当前加载只用 3 类节点标签；数据中的 18 维连续节点属性没有被加载，因而不能说模型利用了完整生化描述 |
| IMDB-BINARY | 演员 ego collaboration graph，Action vs Romance | 500/500 | 19.77/96.53 | 没有节点或边属性；模型只能用连接关系，GNN 代码以 degree one-hot 代替节点特征 |
| BZR | 苯二氮䓬受体配体活性 | 319/86 | 35.75/38.36 | 53 类节点标签；原数据的 3 维连续属性未加载，不能解释成利用了三维几何 |
| COX2 | 环氧合酶-2 抑制活性 | 365/102 | 41.22/43.45 | 35 类节点标签；3 维连续属性未加载 |
| DHFR | 二氢叶酸还原酶抑制活性 | 295/461 | 42.43/44.54 | 53 类节点标签；3 维连续属性未加载 |

MUTAG/PTC 的化学语义、ENZYMES 的蛋白结构语义和 IMDB 的演员网络语义可在
[TU Dortmund 数据集说明](https://chrsmrrs.github.io/datasets/docs/datasets/)核对；
BZR、COX2、DHFR 来自 Sutherland 等人的 QSAR 数据，原任务包含三维分子描述，见
[J. Chem. Inf. Comput. Sci. 原论文](https://pubs.acs.org/doi/10.1021/ci034143r)。
这里必须强调：**数据集原本含有某种信息，不代表本次模型输入真的用了它。**

## 三个 CA 模型究竟在做什么

### CA-SVM

先计算 hard 1-WL 和 ordered-pair 2-WL 颜色；每个 graph-specific token
把基础颜色 embedding、同图其他颜色的 context mean，以及 round、count、
proportion、IDF、graph mass 等标量组合起来。将 token 聚合并归一化后形成
precomputed kernel，可与 hard-WL kernel 混合并作 gamma sharpening，最后用
SVC 分类。

它的优势是高维离散子结构不必再通过小数据训练一个深网络，margin classifier
通常更省样本。值得注意的是，公平重跑在 BZR、DHFR、IMDB 的五个 folds
全都选择 `weight_1wl=1`，COX2 也有四折如此。因此这些成功主要支持
**contextualized 1-WL + SVM**，并不支持“2-WL 是获胜原因”。

### CA-GNN/NegAug

分类 backbone 可以是 GIN/GINE/DGCNN/GCN/GraphSAGE/GAT/PNA；监督交叉熵之外，
加入权重约 0.1 的 WL-guided contrastive loss。`ca_sep` 用固定 1/2-WL 相似度，
`ca_learned` 用训练标签监督 pair-feature MLP，hard negatives 优先挑选结构相近但
标签不同的图。negative augmentation 再对异类目标 embedding 加截断高斯扰动和
margin。

同 backbone、同一阶段的受控比较中，context guidance 对 MUTAG、PTC、IMDB、
BZR、COX2、DHFR 分别约为 +0.021、+0.024、+0.011、+0.017、+0.013、+0.016；
ENZYMES 则约为 -0.005。前六个方向上有支持，但提升都不大。最终复合列中只有
PTC 和 ENZYMES 真正采用了 negative augmentation；对应提升仅 +0.0031 和
+0.0017，远小于 fold std，strong/random/dimension-drop 版本还普遍变差。
所以目前**不能说 NegAug 已被证明显著有效**。

### CA-MLP

它不做 message passing，也不用 SVM，而是把上述固定 token 表示聚合成图向量，
再训练小型全连接网络。`moments` 保留 sum/mean/std/range，`clusters-k4/k8`
先全局 KMeans，再按 cluster 聚合 token，目的是避免 direct sum 把不同局部成分
完全混在一起。

最佳 recipe 在七个数据集都优于 direct sum，幅度为约 +0.009 到 +0.035；BZR、
COX2 选 moments，其余选 cluster。但各数据集 cluster silhouette 只有约
0.024--0.188，因此不能把这些 cluster 直接称为可解释的化学/蛋白 motif；加上
recipe 是看 test mean 选出的，只能说“保留分布异质性”是合理机制，尚不是因果结论。

这些构造与 GIN/1-WL 表达力关系的背景可参考 [GIN 原论文](https://openreview.net/pdf?id=ryGs6iA5Km)
和 [WL subtree kernel 原论文](https://www.jmlr.org/papers/v12/shervashidze11a.html)。

## 新跑的低阶特征消融

为了检查模型是否可能只吃到了大小、密度或标签组成，我增加了一个严格的旋转
五折诊断：scaler 只 fit train，Logistic/RBF-SVM 只按 validation 选择，然后每折
只评估一次 test。

| 数据集 | 多数类 | 仅结构统计 | degree hist | node-label hist | 全部低阶特征 | 最直接的警告/信息 |
|---|---:|---:|---:|---:|---:|---|
| MUTAG | 0.6649 | 0.8624 | 0.8087 | 0.7559 | 0.8836 | GraphCL 水平几乎可由粗统计达到；很强的 size/composition confound |
| PTC_MR | 0.5581 | 0.5612 | 0.5641 | 0.5987 | 0.5961 | 粗统计不足以达到 CA 结果，较高阶排列可能确有增益 |
| ENZYMES | 0.1667 | 0.3583 | 0.2517 | 0.2917 | 0.4167 | 多类功能与结构有关；CA-SVM 在粗特征之上还有明显余量 |
| IMDB-BINARY | 0.5000 | 0.7210 | 0.6580 | n/a | 0.7160 | density/size 已解释大部分结果，复杂模型的净增益有限 |
| BZR | 0.7877 | 0.8519 | 0.8050 | 0.8000 | 0.8590 | 类别不平衡加结构大小差异已非常强，需看 balanced metric |
| COX2 | 0.7816 | 0.7816 | 0.7709 | 0.7967 | 0.8052 | 最优 accuracy 只比简单组合高约 0.011，机制结论很弱 |
| DHFR | 0.6098 | 0.6044 | 0.6772 | 0.6614 | 0.7288 | 标签组成/degree 有信号，但 kernel 方法还获得约 0.08--0.09 |

这不是 context ablation：它只能说明低阶 confound 有多强，不能证明剩余差值来自
模型声称的机制。代码与完整结果位于
[`run_dataset_diagnostic_ablation.py`](run_dataset_diagnostic_ablation.py)和
[`dataset_diagnostic_ablation/`](dataset_diagnostic_ablation/)。

## 逐数据集分析

### MUTAG：GraphCL 观测第一，但最不能讲成确定机制

**有直接证据。** MUTAG 只有 188 张图，类别 63:125。两个类别的平均节点数约
13.94 vs 19.94、边数 14.62 vs 22.40；仅结构统计已得到 0.8624，全部低阶特征
达到 0.8836，接近 GraphCL 的 0.8936。也就是说，当前任务切分中存在很强的图大小/
组成信号。

**较合理机制。** 当前 GraphCL 实现用 GIN encoder、逐层 add-pooling 表示和
node-drop/subgraph 类随机增强。对极小分子集，这可充当正则化：模型学习在删掉
部分节点或截取子图后仍保持 scaffold/motif 的表征，而无需从 188 个标签中完全
监督学习。GraphCL 本身的设计依据见[原论文](https://proceedings.neurips.cc/paper/2020/file/3fe230348e9a12c13120749e3f9fa4cd-Paper.pdf)。

**为什么三个 CA 没有更高。** CA-GNN 的 DGCNN sort pooling 对大小不同的稀疏
分子图是合适的，受控 context 对照也有约 +0.021，因此它到 0.8718 是合理的；
但 1/2-WL kernel 的同类/异类平均相似度差仅约 0.016/0.003，监督 guidance 并不强。
CA-MLP 和 CA-SVM面对的是“小 N、高维稀疏颜色”问题，稳定估计困难；cluster
silhouette 也只有约 0.071/0.188。

**不能下的结论。** GraphCL 比 CA-GNN 高 0.0218，但 CA-GNN fold std 是 0.0673，
GraphCL 又无 std 且协议不同；不能断言 GraphCL 的增强机制真正优于 CA context。
模型还没有使用键类型，因此不能解释为识别了特定化学键型。

### PTC_MR：CA-GNN 观测第一，真正可信的是“高阶结构可能有用”

**有直接证据。** 344 张图的大小跨度为 2--64 个节点。node-label histogram 为
0.5987，全部低阶特征为 0.5961，而 CA-GNN/NegAug 为 0.6425，说明粗计数不能
解释全部差值。最终 DGCNN 配置可以通过 sort pooling 保留局部节点排序信息，较深
WL 半径也能表示单纯 histogram 看不到的原子排列。

**为什么 CA-MLP 非常接近。** CA-MLP 为 0.6343，只差 0.0082；其 k8 聚合能保留
多种 token 组分，而 PTC 有 18 类节点标签和很宽的图大小范围。这与“异质子结构
分开聚合有用”一致，但 silhouette 很低，不能给 cluster 赋予化学含义。

**为什么 CA-SVM 较低。** 公平 CA-SVM 为 0.5900，其固定核和全局归一化可能不如
DGCNN/MLP 灵活处理大范围图尺寸及不同位置的组合；但这是 plausible explanation，
尚无 matched capacity ablation 证明。

**不能下的结论。** negative augmentation 只增加约 0.0031，远小于 0.0568 的
fold std；CA-GNN 与 CA-MLP 也实质难分高下。加之 PTC 键类型未进入 CA-WL，不能把
领先解释为学到了单/双/芳香键的致癌结构。

### ENZYMES：CA-SVM 的优势最有实质性，但输入生物信息并不完整

**有直接证据。** 600 张图六类严格平衡，排除了多数类 accuracy 的解释。图的平均
cycle rank 30.75、clustering 0.453，明显比稀疏小分子复杂；低阶全特征为 0.4167，
公平 CA-SVM 达到 0.5367，领先 CA-MLP 0.065、CA-GNN 0.110。五折选择的核通常
含 hard blend 和 gamma sharpening，并多偏向 1-WL。

**较合理机制。** 六分类、每类仅 100 个样本时，固定 WL 子结构表示加 margin SVM
比再训练深网络更省样本；kernel 可直接比较多轮局部拓扑和 secondary-structure
标签的共现，而 MLP/GNN 还要估计大量参数。这是七个数据集中对“kernel
sample-efficiency”最一致的证据。

**为什么 CA-MLP 第二。** k4 recipe 比 direct sum 高约 0.035，说明将异质 token
分组后再聚合可能比一次求和更适合蛋白结构图。但聚类质量不高，不能称为发现了
alpha-helix/beta-sheet 功能 motif。

**为什么 CA-GNN 不佳。** matched DGCNN 对照里 context 反而约 -0.005；最终
0.4267 来自后续 h/mask/refinement 组合，不能归因于 context guidance。六类小样本
还会放大神经网络方差。

**仍然不能完全肯定。** 数据原有 18 维连续节点属性没有进入当前输入，而酶功能常
依赖几何与理化环境；CA-SVM 又是 transductive 构核并复用了旧搜索出的候选。
因此可说它在“当前离散拓扑输入”上明显占优，不能推广成对完整蛋白功能预测更优。

### IMDB-BINARY：CA-GNN 与 WLCL 应视为并列，密度信号是主角

**有直接证据。** 这是 1000 张无属性演员合作网络，平均 degree 8.89、clustering
0.947。两类平均 density 约 0.559 vs 0.482；仅结构统计已有 0.721。CA-GNN 0.753
与 WLCL 0.751 的差只有 0.002。

**较合理机制。** 在近 clique 的 ego network 中，GCN 的 neighborhood averaging
和 pooling 很自然地编码密度、degree 与局部社群规模；`ca_learned` 再用 pair
features 对相似图施加监督 guidance。matched GCN 中 context 约 +0.011，说明它
可能提供小幅帮助。CA-MLP 的 k4 也略优于 direct sum，符合“不同局部结构成分
分开汇总”的方向。

**不能下的结论。** 没有节点语义可供模型学习，且大部分 performance 已由粗结构
解释；不能说 CA-GNN 学到了更深的电影类型语义。更不能以 0.002 差值宣布胜过
WLCL。此处最诚实的结论是 CA-GNN/WLCL 同一水平。

### BZR：公平 CA-SVM 最高，但要把 raw accuracy 与少数类表现分开

**有直接证据。** 405 张图中类别为 319:86，多数类基线 0.7877。结构统计已经
0.8519，类别平均节点数又约为 36.57 vs 32.70。公平 CA-SVM 为 0.8814；其估计的
balanced accuracy 约 0.776，优于 CA-GNN 的约 0.739，所以它不只是多预测多数类，
但 raw accuracy 的确被不平衡抬高。

**较合理机制。** 小样本、高维原子标签的 QSAR 任务适合固定子结构核加 SVM；五个
fold 都选 `weight_1wl=1`，说明较稳定的是 1-WL 局部环境而非 ordered-pair 2-WL。
CA-MLP 选择 moments，这也符合“同类局部环境的均值之外，方差和范围有用”。

**为什么 CA-GNN/MLP 没赢。** 神经网络需要在仅 86 个少数类图上学习参数，方差和
类别权重权衡都会更敏感；固定核更省样本。不过 CA-GNN 的 GINE 在此并没有真正
的 edge attributes，只收到常量 edge feature，因此不能把它解释为利用了键信息。

**不能下的结论。** CA-SVM 与 CA-GNN 的 fold 波动区间重叠；3 维原始分子属性又
被省略。结果支持当前拓扑输入上的 SVM，不支持“学到了受体结合三维构象”或“2-WL
决定胜负”。

### COX2：0.8160 的观测第一几乎没有足够证据支撑独特机制

**有直接证据。** 类别 365:102，多数类基线已达 0.7816；低阶全部特征 0.8052。
CA-GNN 0.8160 与公平 CA-SVM 0.8137 只差 0.0023。CA-GNN 的少数类 recall 约
0.306、balanced accuracy 约 0.633；CA-SVM 对应约 0.353 和 0.648。以类别均衡
指标看，反而是 CA-SVM 略好。

**较合理机制。** GCN 加 learned guidance 可能在相似分子局部环境间作平滑；
matched comparison 约 +0.013。CA-SVM 的核则在小样本高维 motif 上更稳。两者都
符合数据，但现有实验无法裁决是哪种机制真正更好。

**为什么 CA-MLP 较低。** 其 class-weighted loss 可能牺牲 raw accuracy 来照顾
少数类，moments 又丢掉部分位置关系；但 CA-MLP 没保存可比的 fold predictions，
目前无法核查 balanced accuracy，因此这只是假设。

**不能下的结论。** context kernel 的同/异类相似度差约 0.001/0.002，几乎没有
全局 separation；模型又不含 3D 属性。这里没有根据把 0.011 的领先解释为发现了
COX2 抑制的结构机制。最合理报告是 CA-GNN/CA-SVM 统计上未分胜负。

### DHFR：CA-SVM、DGK 和 CA-MLP 是同一领先组

**有直接证据。** 756 张图，类别 295:461。低阶全特征 0.7288，而 CA-SVM
0.8214、DGK+SVM 0.8148、CA-MLP 0.8096，说明仅靠 degree/label composition
不足以解释领先。公平 CA-SVM 五折全选 `weight_1wl=1`；其 balanced accuracy
约 0.804，也不是单纯多数类效果。

**较合理机制。** DHFR 是较大的稀疏分子图，局部原子环境多而训练图仍不算多；
WL/DGK 类离散 motif 加 SVM 无需端到端估计 message-passing 参数，因此比 classic
GNN 的 0.60--0.63 更合适。CA-MLP k8 比 direct sum 高约 0.011，也说明多成分聚合
可能有用。

**为什么 CA-GNN 较低。** matched GIN 中 context 有约 +0.016，但最终仍只有
0.7963；全局 kernel 的同/异类 gap 接近零，contrastive guidance 可能噪声较大。
不过其配置受 test selection 和全标签 scaler/threshold 影响，不能把差距干净地
归因于架构。

**不能下的结论。** CA-SVM 只比 DGK 高 0.0066、比 CA-MLP 高 0.0118，均小于
fold std；三者应视为同一领先组。由于 3D 属性未用，也不能解释为学到了配体的
真实结合构象。

## 总结：目前最稳妥的答案

1. **最有说服力的适配是 ENZYMES 上的 CA-SVM。** 六类平衡、领先幅度大，而且
   低阶消融无法解释全部结果；“固定 WL 表示 + margin classifier 在小样本多类上
   更省样本”是较强解释。它仍不是完全 inductive、未受搜索历史影响的最终证据。
2. **PTC 上可以说 CA family 整体有优势，不能说 NegAug 已成功。** CA-GNN 与
   CA-MLP 都超过粗统计和大多数对照，但彼此差值及 NegAug 增益都远小于方差。
3. **IMDB、COX2 没有可靠的单一冠军。** 前者 CA-GNN/WLCL 几乎相等，后者
   CA-GNN/CA-SVM 几乎相等；讲“为什么恰好第一”会超出证据。
4. **MUTAG、BZR 有很强的低阶 confound。** 高分不必然代表发现了复杂 motif；
   MUTAG 的图大小差异和 BZR 的类别不平衡尤其需要警惕。
5. **DHFR 支持 kernel/固定表征路线，不足以区分 CA-SVM、DGK、CA-MLP。**
6. **2-WL 和 negative augmentation 都尚未被当前结果证明为主要增益来源。**
   公平 CA-SVM 的多个赢家实际只用 1-WL；NegAug 的两个正增益都极小。

## 下一轮最值得跑的实验

按信息价值排序，而不是按运行方便排序：

1. 完全 nested、完全 fold-local 地重跑三个 CA：每折只在 train 建 WL 字典、IDF、
   KMeans、class scaler、threshold；validation 选所有配置；test 只在最后访问一次。
2. 对 CA-GNN 做同 backbone 的 `context_weight=0`、1-WL only、2-WL only、去掉
   contrastive、去掉 learned guidance、去掉 NegAug 六组 matched ablation，固定
   seed/split/训练预算，至少 10 个重复 seeds。
3. 对 CA-SVM 去掉 hard blend、分别 1-WL/2-WL、inductive unknown-color handling，
   不复用旧 test-search 的 mask/h 候选。
4. BZR/COX2/DHFR 同时报 accuracy、balanced accuracy、macro-F1、AUROC 和每类
   recall；否则多数类占比会掩盖模型差别。
5. 分子任务补一组 edge-label on/off；ENZYMES 补 node attributes on/off；BZR/
   COX2/DHFR 补 3D attribute on/off。只有这样才能把现实世界信息与性能机制对应起来。
6. 分子数据增加 scaffold split；若随机切分优势在 scaffold split 消失，就说明当前
   模型更多是在利用相似 scaffold，而非跨化学系列泛化。

关于 benchmark 调参与评估陷阱，可参考
[Errica 等人的公平 GNN 比较](https://openreview.net/forum?id=4MvxSiG10uu)和
[TUDataset 论文](https://arxiv.org/abs/2007.08663)。本报告的结论刻意保守：凡是
没有 matched ablation、严格 nested selection 或可比方差支持的地方，都没有把
“结构上说得通”写成“实验已经证明”。

