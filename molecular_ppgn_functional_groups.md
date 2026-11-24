# 分子图分类方案：全部节点对状态与固定官能团传播

本文固定前面讨论的一个具体架构：用四种化学键初始化全部有序节点对；每个官能团实例作为一个确定的 group；每层同时计算 PPGN 的 pair 消息和官能团消息，融合后继续更新 pair 状态。本文描述的是一个待验证的设计，不将其表述为已证明严格强于 PPGN 或已确认具有新颖性的算法。

## 1. 输入与符号

输入是分子图 G=(V,E)，n=|V|。x_i∈R^{d_x} 是原子 i 的属性向量，至少区分元素类别；其余属性沿用数据集的一致表示。t=0,…,L−1 是传播层编号，L 是总层数。

| 符号 | 形状或含义 |
|---|---|
| p_{ij}^t | pair (i,j) 的独立状态，维度 d_p^t |
| P^t | 全部 pair 状态，n×n×d_p^t |
| r_{ij} | 六类 pair 关系的 one-hot，维度 6 |
| (τ_a,S_a) | 官能团实例 a：类型 τ_a 与核心原子集合 S_a |
| m=m(G) | 分子中识别出的官能团实例总数 |
| z_a^t | 官能团实例 a 的 embedding，维度 d_g |
| Z^t | 全部 group embeddings，m×d_g |
| λ_t | 第 t 层控制 group 分支贡献的可训练标量，允许取 0 |
| ∥ | 沿特征维度拼接 |
| ⊙ | 逐元素相乘 |

同一层内的 MLP 对全部相应 pairs/groups 共享参数；不同层可以使用不同参数。

## 2. 六类 pair 关系与初始化

关系类别包括对角线、非边和四种化学键。它们是六种 pair 关系，不是六种化学键。

| 关系 | r_{ij} |
|---|---|
| SELF：i=j | [1,0,0,0,0,0] |
| NONEDGE：i≠j 且没有化学键 | [0,1,0,0,0,0] |
| SINGLE：单键 | [0,0,1,0,0,0] |
| DOUBLE：双键 | [0,0,0,1,0,0] |
| TRIPLE：三键 | [0,0,0,0,1,0] |
| AROMATIC：芳香键 | [0,0,0,0,0,1] |

使用类别编码，不把类型编号当作普通加权邻接矩阵中的数值。采用一致的分子标准化及芳香键表示。

\[
p_{ij}^{0}=E_{\mathrm{init}}\big([x_i\|x_j\|r_{ij}]\big).
\]

E_init 是共享编码器。为了保留下文的表达能力结论，它必须有能力保留原子类别和六类关系的区别；可直接保留原始拼接编码或无损填充，再进行可训练处理，不能任意压缩后假定区分能力自动成立。

保存全部 n² 个有序 pairs，包括 (i,i)、有键 pairs 和没有键的 pairs。虽然输入无向键类型满足 r_{ij}=r_{ji}，内部仍按有序 pairs 计算。独立 pair 状态跨层持续更新，不在每层仅由两个节点状态重建。

## 3. 确定官能团 instances，取消随机

预先固定一套官能团 SMARTS 规则表。规则表明确每个类型的匹配条件与核心原子集合；用于判定化学环境的上下文原子，不自动全部计入 group。规则表是本架构的输入配置，预训练与下游任务共用同一配置。

识别结果记为

\[
\mathcal F(G)=\{(\tau_a,S_a)\}_{a=1}^{m(G)}.
\]

- 一个具体官能团实例对应一个 group，同类的不同实例分别建组。
- 按“官能团类型、核心原子集合”去除重复匹配。
- 保留不同类型的重叠匹配，允许一个原子属于多个 groups。
- group 大小由官能团定义决定，取消三、四、五元组的大小限制。
- m(G) 由识别结果决定，不抽样、不逐层重抽，也不使用任意截断来凑固定 m。
- 不属于任何官能团的原子仍保留在全部 pairs 中。

官能团识别与成员索引可在数据预处理时缓存。网络层中固定 S_a 与 τ_a，但每层重新计算该 group 的 embedding。不能把匹配结果的枚举序号作为特征。

## 4. 一层传播的连接规则

| 路线 | 本方案固定的连接方式 |
|---|---|
| pair→pair | PPGN 对同一个中间节点 k 的两个 pairs 联合聚合 |
| pairs→group | 聚合该 group 内 S_a×S_a 的全部有序 pairs |
| group→group | 所有官能团实例之间做 self-attention，包含自身 |
| group→pairs | 仅写回两个端点均属于该 group 的 pairs |

本方案不是将 n²+m 个 tokens 另行构成任意全连接 attention 图。跨官能团关系依靠 group attention 注入相关 pairs，再通过后续 PPGN 更新传播。

```mermaid
flowchart TD
    P["当前 pair 状态 Pᵗ"] --> B["PPGN 联合聚合"]
    P --> Z["按官能团汇总 pairs"]
    F["固定官能团实例"] --> Z
    Z --> A["官能团之间 self-attention"]
    A --> C["写回所属 pairs"]
    B --> U["融合为 Pᵗ⁺¹"]
    C --> U
    U --> R["重复 L 层后读取图表示"]
```

### 4.1 PPGN 分支

从当前 P^t 计算

\[
m_{ij}^{t}=\sum_{k=1}^{n} f_t(p_{ik}^{t})\odot g_t(p_{kj}^{t}),
\]

\[
b_{ij}^{t+1}=\eta_t\big([p_{ij}^{t}\|m_{ij}^{t}]\big).
\]

f_t,g_t:R^{d_p^t}→R^{d_m}，η_t:R^{d_p^t+d_m}→R^{d_p^{t+1}}。自身信息分支取 identity；η_t 可实现对应 PPGN 的拼接保留或 pointwise post-MLP，并应预留足够容量。

对每个同一个 k，先联合 (i,k) 和 (k,j)，再对全部 k 求和。不能将这项完整聚合改成抽样官能团后直接沿用 PPGN 的保证。

### 4.2 从旧 pair 状态构造官能团 embeddings

\[
z_a^t=\rho_t\left(\left[\sum_{u\in S_a}\sum_{v\in S_a}\phi_t(p_{uv}^{t})\ \middle\|\ E_{\mathrm{FG}}(\tau_a)\ \middle\|\ |S_a|\right]\right).
\]

φ_t:R^{d_p^t}→R^{d_φ}，E_FG 是官能团类别的可训练 embedding 表，类型向量维度为 d_type；ρ_t:R^{d_φ+d_type+1}→R^{d_g}。

组内求和包含对角线与非边，共 |S_a|² 项。例如 S_a={2,3} 时读取 p_22、p_23、p_32、p_33。此步骤与 PPGN 分支都读取同一个旧状态 P^t，合并前不混用新旧状态。

这是一种对组内 pair 特征 multiset 的聚合；它不被假定为整个诱导子图的无损编码。

### 4.3 官能团之间的 self-attention

将 z_a^t 按行组成 Z^t∈R^{m×d_g}，计算

\[
Q=Z^tW_Q^t,\qquad K=Z^tW_K^t,\qquad V=Z^tW_V^t,
\]

\[
T^t=\operatorname{softmax}_{\mathrm{row}}\left(\frac{QK^\top}{\sqrt{d_g}}\right),
\qquad \widetilde Z^t=Z^t+T^tV.
\]

三个 W 都为 d_g×d_g 的可训练矩阵。T_ab 表示 group a 从 group b 读取信息的权重，每行权重之和为 1；Z^t+T^tV 保留组自身表示并加入组间消息。这里固定单头版本即可，多头不是本方案的必要条件。

### 4.4 写回所属 pairs

\[
c_{ij}^{t}=\sum_{a:\,i\in S_a,\,j\in S_a}\psi_t(\widetilde z_a^t),
\]

其中 ψ_t:R^{d_g}→R^{d_p^{t+1}}。属于多个 groups 的 pair 接收多个消息的和；两个端点没有共同所属 group 的 pair，直接 group 消息为零。

### 4.5 融合并进入下一层

\[
\boxed{p_{ij}^{t+1}=b_{ij}^{t+1}+\lambda_t c_{ij}^{t}.}
\]

两项的维度相同。λ_t 是允许取零的可训练标量。P^{t+1} 包含融合后的全部 pair 状态，供下一层重新计算基础消息与官能团 embeddings。

若 m=0，显式跳过空 attention，定义所有 c_{ij}^t=0。不要用对零向量调用带 bias 的 MLP 代替空消息求和。

## 5. 图表示、分类与训练

运行 L 层后，分别汇总对角与非对角 pairs：

\[
r_G=\left[\sum_{i=1}^{n}p_{ii}^{L}\ \middle\|\ \sum_{i\ne j}p_{ij}^{L}\right]\in\mathbb R^{2d_p^L}.
\]

对于单标签分类，设类别数为 C：

\[
\widehat y=\operatorname{softmax}\big(\operatorname{MLP}_{\mathrm{cls}}(r_G)\big)\in\mathbb R^C,
\qquad \mathcal L=-\log\widehat y_{y}.
\]

y 是真实类别编号。分类 loss 联合更新初始化编码器、所有 MLP、官能团类别 embedding、attention 参数、λ_t 与分类头；SMARTS 规则和成员集合不训练。多任务二分类可相应使用 sigmoid 与有效标签上的 BCE，不改变传播部分。

不额外要求将 pair 状态压缩回 n 个节点后再分类，也不引入绕过全部 pairs 的 group-only readout。

## 6. 一个化学结构与一层计算示例

用带原子编号的结构 CH3_1—C_2(=O_3)—CH2_4—C_5≡N_6。例子忽略显式氢节点，原子编号仅用于讲解，不作为模型特征。

| 原子对 | 输入键类型 |
|---|---|
| (1,2)、(2,4)、(4,5) 及反向 | SINGLE |
| (2,3) 及反向 | DOUBLE |
| (5,6) 及反向 | TRIPLE |
| (i,i) | SELF |
| 其余不同原子 pairs | NONEDGE |

假设规则表在此例识别 carbonyl 核心 S_1={2,3} 与 nitrile 核心 S_2={5,6}。组成员跨层固定。

为了手算，仅展示 SINGLE、DOUBLE、TRIPLE 三个可见通道，写成 p=(s,d,t)。六类关系与原子类别仍属于实际初始化配置；下面选取的低维参数仅演示数值流动，不用于证明表达能力。

令可见通道上的 f、g、φ、ψ 为 identity，η([p,m])=p+m；ρ 仅返回 pair 求和部分，暂不使用类别与组大小输入。

初始双键 pair 为 p_23^0=(0,1,0)，三键 pair 为 p_56^0=(0,0,1)，SELF 与 NONEDGE 在这三个可见通道均为零（实际由其余输入通道区分）。

组内池化得到

\[
z_1=(0,2,0),\qquad z_2=(0,0,2).
\]

因为每条无向键的两个有序方向都被求和。设 W_Q=W_K=0、W_V=I，使两个 groups 等权 attention，则

\[
T=\begin{bmatrix}1/2&1/2\\1/2&1/2\end{bmatrix},
\qquad \widetilde z_1=(0,3,1),\quad \widetilde z_2=(0,1,3).
\]

对 pair (2,3)，每个中间节点 k 对应的逐通道乘积在可见通道上均为零，所以 b_23^1=(0,1,0)。它属于 S_1，收到 c_23=(0,3,1)。同理，b_56^1=(0,0,1)，c_56=(0,1,3)。令 λ_0=1，得到

\[
p_{23}^{1}=(0,4,1),\qquad p_{56}^{1}=(0,1,4).
\]

pair (2,5) 不属于任何同一官能团，c_25=0，但 PPGN 分支仍能通过单键路径 2—4—5 得到 m_25=(1,0,0)，所以 p_25^1=(1,0,0)。

更新后的数值是 latent features，不是新化学键标签。例如 p_23 第三个可见通道出现数值，表示它接收了来自 nitrile group 的信息，并不表示原双键变成了三键。

全部 pairs 同样更新，再重复后续层，最后用第 5 节的 readout 得到图向量并分类。

## 7. CUDA 与矩阵实现

PPGN 核心按 feature channel 做矩阵乘法：

\[
M^t[:,:,c]=f_t(P^t)[:,:,c]\,g_t(P^t)[:,:,c],\qquad c=1,\ldots,d_m.
\]

MLP 对展平后的 n²×d_p 矩阵逐行共享应用。官能团部分定义稀疏归属矩阵 B∈{0,1}^{m×n²}：

\[
B_{a,(i,j)}=\mathbf1[i\in S_a\land j\in S_a].
\]

于是组内池化对应 Bφ(P_flat)，写回对应 B^Tψ(Z_tilde)。官能团类别与大小作为额外特征拼接到池化结果。实际无需构造 dense B，可用固定索引的 gather、segment sum/scatter_add 或合适的稀疏矩阵操作。attention 在 m 个 groups 上做矩阵乘法与 row softmax。

同一图的成员索引全程复用。不同图的 n、m 可用 padding 和 masks 批量计算；padding 不参与 group attention 或 graph readout。官能团识别属于可缓存的数据预处理，神经网络的前向与反向可以在 CUDA 上完成。

记 K_G=Σ_a|S_a|²。一次前向层的主要量级包括：PPGN 联合聚合 O(n³d_m)，pair MLP 的特征变换成本，group 收集/写回约 O(K_Gd)，group attention 交互 O(m²d_g) 与其投影成本。这里 d 表示相应操作的特征宽度，而非固定新增变量。

单层 pair 状态存储为 O(n²d_p)，group 临时存储为 O(md_g)；朴素 attention 还可能存 O(m²) 权重。训练还需保留反向所需激活。取消抽样 groups 并不会消除 PPGN 的立方时间项。

## 8. PPGN 下界与置换性质

当所有 λ_t=0 时，group 分支无法影响 pair 状态或 pair-only readout，网络精确退化为选定的使用相同键类型编码的 PPGN backbone。

因此，在初始化保留必要标签、MLP/η 具有足够容量、深度足够等与 PPGN 相应的条件下，模型族可以恢复 PPGN。该结论是表达能力下界，不意味着任意固定有限宽度、层数、初始化或训练结果都达到 2-FWL，也不证明加入官能团后严格强于 PPGN。

原子重编号会同步重编号 pairs 与官能团成员集合。组内求和不依赖原子顺序，共享 self-attention 对 groups 的排列等变，写回保持对应关系，最终对角/非对角求和实现 graph-level invariance。这里要求按完整实例集合处理官能团，而不把任意匹配枚举序号当作特征。

比较实验中的 PPGN baseline 应使用相同的原子属性、六类关系输入和数据划分，从而单独考察官能团分支带来的变化。

## 9. 参考资料

- [Maron et al., Provably Powerful Graph Networks, NeurIPS 2019](https://proceedings.neurips.cc/paper_files/paper/2019/file/bb04af0f7ecaee4aae62035497da1387-Paper.pdf)：基础 pair 更新与 2-FWL/3-WL 表达能力构造。
- [RDKit Bond 类型](https://www.rdkit.org/docs/cppapi/classRDKit_1_1Bond.html)：SINGLE、DOUBLE、TRIPLE、AROMATIC 等类型。
- [RDKit SMARTS substructure matching](https://www.rdkit.org/docs/GettingStartedInPython.html#substructure-searching)：从查询规则获取匹配的原子索引。

官能团规则表的具体类型清单是需要固定的数据配置；本文给出了匹配实例、去重、重叠与核心原子范围的处理规则，不假定存在唯一通用的官能团划分。
