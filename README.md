# Higher-order Graph Neural Network Pretraining for Molecular Property Prediction

## Abstract

Molecular assays label only a fraction of the compounds available for pretraining. Computed properties offer a source of supervision for these larger collections. A functional group can recur in different chemical environments, so we ask how a pretrained encoder can preserve the context of each occurrence. Generic order-$k$ graph networks can encode joint atom interactions at a cost of $O(n^k)$ tuple states. We introduce a functional-group-aware Provably Powerful Graph Network (FG-PPGN) that combines an order-2 pair backbone with explicit functional-group instances. Each instance reads the ordered atom pairs in its matched core, exchanges information with other instances in the molecule, and writes its contextualized state back to the same pairs. We pretrain this encoder on ZINC-250K with labels derived from the quantitative estimate of drug-likeness (QED) and evaluate transfer on six MoleculeNet datasets. Across all six downstream datasets, matched-capacity scratch controls separate functional-group propagation from parameter count, and QED initialization raises FG-PPGN's two-assignment mean ROC-AUC from 0.6817 to 0.7455.

## 1. Introduction

Consider 2-hydroxybenzaldehyde and 4-hydroxybenzaldehyde. Our substructure rules find one phenol, one aldehyde, and one benzene ring in each molecule. Moving the hydroxyl group from the ortho to the para position changes the shortest path between the phenolic and carbonyl oxygens from four bonds to six. In the ortho isomer, the phenolic hydroxyl can form an intramolecular hydrogen bond with the carbonyl oxygen. Experiments on matched series show that the effects of intramolecular hydrogen bonding on permeability and solubility depend on the conformations accessible in each solvent. Matched molecular pair studies likewise find that the local environment of a substitution helps predict its effect. The two isomers illustrate what a molecule-wide group count discards when substitution position matters. [[11]][kuhn] [[15]][modelli] [[17]][papadatos]

We use *higher-order interaction* to mean a learned dependence on the joint arrangement of three or more atoms, or on the joint context of several functional groups. For example, an update to atom pair $(i,j)$ can depend on how *both* endpoints relate to the same third atom $k$. The Weisfeiler–Leman (WL) hierarchy provides a reference for the structural expressiveness of such updates. Its first level, 1-WL, repeatedly updates each atom’s label from its current label and the multiset of neighboring labels. With the same initial labels, standard neighborhood aggregation is bounded by 1-WL, and a graph isomorphism network (GIN) can attain that bound with injective aggregation and readout. WL measures which structures an architecture can distinguish. Whether such a distinction helps predict an assay outcome is an empirical question. [[16]][morris] [[23]][xu]

GIN+ with random-walk structural encodings (GIN+RWSE) enriches each atom with its probabilities of returning to itself after walks of different lengths. These probabilities summarize topology around the starting atom while discarding the identities of the other atoms visited. Higher-order invariant and equivariant networks instead assign states to vertex tuples. In principle, order-$k$ networks form a hierarchy matching $k$-WL, but their $n^k$ tuple tensors rapidly become impractical. Maron et al. obtain a useful point in this hierarchy with a reduced order-2 PPGN. It stores every ordered pair and composes $(i,k)$ with $(k,j)$ through matrix multiplication, achieving 3-WL expressive power without explicitly storing triples. The pair tensor remains cubic in arithmetic and quadratic in memory. [[5]][dwivedi] [[13]][luo] [[14]][maron] [[16]][morris]

FG-PPGN starts from this practical order-2 backbone instead of increasing the dense tensor order. Each functional-group occurrence reads the current states of the ordered pairs inside its core. After attention among the groups of one molecule, the instance returns its contextualized message to those same pairs. Two occurrences of the same type can therefore carry different states, overlapping groups can address the same pair, and later pair products can propagate their messages beyond the matched atoms. The group branch is a chemically selected higher-order context over variable-size atom sets. It preserves the implemented pair-only PPGN as a special case and avoids enumerating every possible atom triple or quadruple.

We compare the source encoders at the same pair width and evaluate transfer on six scaffold-split benchmarks. On every downstream dataset, a wider pair-only control matches FG-PPGN's parameter count, and a separate comparison varies initialization within FG-PPGN. We also perturb group memberships at fixed weights to measure how the fitted networks use the matched atoms.

## 2. Related Work

### 2.1 Message passing, random walks, and WL expressiveness

Gilmer et al. formalized molecular message passing as a sequence of local updates followed by an invariant readout. GIN updates atoms by multiset aggregation. D-MPNN passes messages along directed bonds and excludes the immediate reverse edge. Luo et al. showed that edge features, residual blocks, normalization, and structural encodings make classical GNNs competitive graph-level baselines. Our GIN+RWSE uses this design with random-walk return probabilities studied by Dwivedi et al. The added input can resolve ties left by 1-WL on the original labels. A uniformly labeled triangular prism and $K_{3,3}$ each have six degree-three vertices, yet only the prism admits a three-step return to the starting vertex. [[5]][dwivedi] [[8]][gilmer] [[13]][luo] [[23]][xu] [[24]][yang]

Higher-order GNNs lift propagation to sets or tuples of vertices. General order-$k$ invariant networks can match the distinguishing power of $k$-WL for $k\geq2$, at the cost of processing high-order tensors. In Maron et al.’s practical PPGN, channel-wise matrix products aggregate $(i,k)$ and $(k,j)$ jointly over $k$. This reduced order-2 construction simulates folklore 2-WL (2-FWL), which has the graph-distinguishing power of 3-WL under their convention. FG-PPGN retains that complete pair tensor and allocates one additional state per matched chemical group. It uses domain knowledge to select variable-size higher-order contexts while its dense structural state remains order 2. Maron et al.'s WL result concerns the expressive capacity of the architecture family. Section 3.3 describes the relation to our finite, trained encoder. [[14]][maron] [[16]][morris]

### 2.2 Functional groups and molecular substructures

A functional group identifies atoms in a bonding environment associated with characteristic chemical behavior. Ertl’s extraction algorithm retains parts of the immediate environment to distinguish, for example, an alcohol from a phenol. Once a substructure has been recognized, several representations are possible. Graph Substructure Networks attach counts of selected patterns to vertices or edges according to the roles they occupy in a match. These counts distinguish structural roles before message passing begins. KANO retrieves functional-group embeddings from a chemical knowledge graph, combines them by attention into a molecule-specific prompt, and adds the prompt to each atom’s input representation. The prompt lets each atom access the chemical composition of the whole molecule. [[3]][bouritsas] [[6]][ertl] [[7]][fang]

MolHMPN is a close precedent for using functional-group *instances* during propagation. It uses detected groups to initialize a hypergraph, computes representations on the graph and hypergraph, and uses the learned embeddings to modify hyperedge membership. In FG-PPGN the SMARTS match fixes membership throughout propagation. What changes at each layer is the state of the instance, which it computes from its current atom pairs and the other groups in the molecule. Two amides on the same scaffold can therefore share a type embedding while returning different messages to their respective carbonyl pairs. Pooling a group to a molecule-wide prompt would discard the identity of the pairs to which that particular message belongs. [[4]][chen] [[7]][fang]

### 2.3 Molecular pretraining

Hu et al. investigated attribute masking and context prediction alongside graph-level supervision and found that the choice of source task affects downstream transfer. GROVER predicts local atom and bond environments and uses functional-group presence as a graph-level target. A molecule with two amides receives the same amide label as one with a single amide. MGSSL represents arrangement by fragmenting each molecule with BRICS and additional rules, building a tree of nonoverlapping motifs, and predicting whether to add a child motif and, if so, its type. FG-PPGN uses overlapping occurrences during both source and downstream training. One carbonyl pair can consequently take part in several group updates. [[10]][hu] [[18]][rong] [[25]][zhang]

MolCLR trains on pairs of augmented views using atom masking, bond deletion, and subgraph removal. Agreement across those views encourages the encoder to retain information that survives a perturbation. Our source signal is the quantitative estimate of drug-likeness (QED), a computed molecular descriptor with contributions from hydrogen-bonding capacity and structural alerts. This supplies supervision for atom and pair encoders on molecules without assay measurements. Each receives a new prediction head when transferred to a measured endpoint. [[2]][bickerton] [[21]][wang]

### 2.4 Multi-view molecular representations

Molecular pretraining can also use complementary views. GraphMVP pairs two-dimensional graphs with three-dimensional conformers, and 3D Infomax transfers geometric information into a graph encoder. Contrastive representation distillation aligns teacher and student coordinates using paired examples. Appendix B compares a learned alignment model with the fixed average of logits from independently trained atom and pair encoders. [[12]][liu] [[19]][stark] [[20]][tian]

## 3. Methods

### 3.1 Molecular inputs and group membership

Let $G=(V,E)$ be a molecular graph with $n$ atoms. Each atom has categorical features for atomic number, chirality, degree, formal charge, hydrogen count, hybridization, aromaticity, and ring membership. For every ordered pair $(i,j)$, $r_{ij}$ takes one of six values representing a self-pair, a nonedge, or a single, double, triple, or aromatic bond. A shared encoder initializes $p^0_{ij}$ from the concatenation of the two atom embeddings and a relation embedding. Self-pairs and nonbonded pairs both persist throughout the network.

We apply 29 fixed SMARTS substructure rules to obtain instances $\mathcal F(G)=\{(\tau_a,S_a)\}_{a=1}^{m}$, where $\tau_a$ is a type and $S_a$ is a set of core atoms. Mapped query atoms enter the core. An unmapped atom can constrain a match while remaining outside that instance’s core. We deduplicate matches by type and core atom set and retain overlapping instances. The vocabulary includes functional groups as well as common structural motifs, such as benzene rings. For example, the rules identify two amide instances and one urea instance in $\mathrm{H_2N{-}C(=O){-}NH_2}$. The carbonyl C–O pair belongs to all three instances, whereas the pair formed by the two nitrogen atoms belongs only to the urea instance. [Rule definitions and core-atom maps](molecule_gnn/functional_groups.py)

### 3.2 Functional-group-aware pair propagation

At layer $\ell$, both branches read the current pair tensor $P^\ell$. Figure 1 traces their contributions to the update of one ordered atom pair. The PPGN branch composes incoming and outgoing pairs through a common atom using a channel-wise product,

$$
M^\ell_{ij}=\sum_{k=1}^{n} f_\ell(p^\ell_{ik})\odot g_\ell(p^\ell_{kj}),\qquad
b^\ell_{ij}=\eta_\ell\bigl([p^\ell_{ij},M^\ell_{ij}]\bigr).
$$

Brackets denote concatenation and $\odot$ denotes elementwise multiplication. The maps $f_\ell$ and $g_\ell$ are pointwise MLPs. The map $\eta_\ell$ includes a pointwise MLP, layer normalization, and dropout. In parallel, instance $a$ reads all ordered pairs in $S_a\times S_a$, including diagonal pairs and nonedges,

$$
u^\ell_a=\rho_\ell\!\left(\left[
\sum_{i,j\in S_a}\phi_\ell(p^\ell_{ij}),\ e_\ell(\tau_a),\ |S_a|
\right]\right).
$$

The type embedding $e_\ell(\tau_a)$ distinguishes chemical rules, and the size feature records the number of core atoms. Stacking the instance vectors as rows of $U^\ell$, we compute single-head self-attention over the groups of one molecule. With $Q=U^\ell W_Q$, $K=U^\ell W_K$, and $V_g=U^\ell W_V$, the update is

$$
\widetilde U^\ell=\operatorname{LayerNorm}\!\left(U^\ell+
\operatorname{softmax}_{\rm row}(QK^\top/\sqrt{d_g})\,V_g\right),\qquad
p^{\ell+1}_{ij}=b^\ell_{ij}+
\lambda_\ell\sum_{a:\ i,j\in S_a}\psi_\ell(\widetilde u^\ell_a).
$$

![A branched molecule with the primary amine, alcohol, and amide circled. Solid arrows connect the three groups. Dashed arrows trace pooling from the amide pair matrix and writing back to the highlighted oxygen–nitrogen pair.](auto_explore/explore6/paper_experiments/figures/fg_instance_propagation.png)

**Figure 1. Functional-group message passing in one FG-PPGN layer.** Each circled instance attends to the others along the solid arrows. Dashed arrows trace the amide as it pools the nine ordered pairs of its core and writes its contextualized message back to each pair. At the highlighted entry, this message adds to the PPGN update $b^\ell_{ij}$ for the carbonyl oxygen ($i$) and amide nitrogen ($j$). [Vector PDF](auto_explore/explore6/paper_experiments/figures/fg_instance_propagation.pdf)

Messages from overlapping groups add. A pair outside every group receives the PPGN update through $b^\ell_{ij}$ and can receive group information indirectly through a later pair product. When a molecule has no match, the group sum is empty. Setting every learned $\lambda_\ell$ to zero recovers the implemented pair-only backbone with the same pair weights. We use four layers, 128-dimensional pair and group states, 96 product and group-pooling channels, 32-dimensional type embeddings, and initialize $\lambda_\ell=0.1$. The molecular embedding $h_t=[\sum_i p^L_{ii},\sum_{i\ne j}p^L_{ij}]$ has dimension 256 and feeds a task-specific classifier.

### 3.3 Symmetry, WL scope, and computational cost

The propagation rule respects the indexing symmetries of its inputs. Reordering a molecule’s group list permutes the rows and columns of the attention matrix together. Each message still returns to the same core pairs. Likewise, relabeling the atoms of a featurized graph and their memberships relabels the two indices of every pair state. The diagonal and off-diagonal readout sums are invariant to this relabeling. The network can therefore distinguish two occurrences through their environments while giving the same molecular prediction for a different enumeration of the same inputs at inference.

Group attention is global within a molecule. It receives the type, size, and pooled pair state of each occurrence. Relative placement enters through the pair states. An earlier pair product accumulates information from intermediate atoms, and later layers can carry the two instances’ messages through pairs joining their neighborhoods. The model observes a two-dimensional labeled bond graph. Inferring the geometry of a specific hydrogen bond would require additional conformational information.

Maron et al. establish 3-WL distinguishing power for a family of order-2 networks with pair products. For the four-layer encoder used here, setting every $\lambda_\ell$ to zero recovers the implemented pair-only PPGN. We use *molecular 2-WL+* to denote this complete ordered-pair computation with additional context from matched chemical groups. [[14]][maron]

At fixed channel width, dense pair products require $O(n^3)$ arithmetic per layer and the pair states occupy $O(n^2)$ memory. A generic dense order-$k$ model requires $O(n^k)$ states before accounting for its updates. FG-PPGN instead adds $m$ group states. Within-group pooling and write-back visit $\sum_a |S_a|^2$ pair memberships, and group attention forms $m^2$ scores. Rule matching is performed once during preprocessing. A six-atom ring therefore contributes one group vector and 36 references into the existing pair tensor instead of a new dense order-6 tensor.

### 3.4 Pretraining and downstream evaluation

For GIN+RWSE, let $T=D^{-1}A$ be the transition matrix of the unweighted bond graph, with a zero row for an isolated atom. Atom $i$ receives the return probabilities $((T^1)_{ii},\ldots,(T^{20})_{ii})$. Batch normalization and a linear map turn this vector into 32 features, which we concatenate with 96 learned atom features. Ten bond-aware GIN layers update the atoms using sum aggregation, residual connections, batch normalization, feed-forward blocks, and dropout. Summing the final atom states gives $h_s\in\mathbb R^{128}$. Separate prediction heads produce the task logits $\ell_{\rm GIN}$ and $\ell_{\rm FG}$.

The source task labels a ZINC-250K molecule positive when its supplied quantitative estimate of drug-likeness (QED) is at least 0.70. QED is computed from descriptors that include lipophilicity, hydrogen bonding, and structural alerts. We train compact PPGN, compact FG-PPGN, and wide FG-PPGN source models. For downstream transfer, we copy the selected backbone parameters, initialize a new head for the target endpoints, and fine-tune the encoder and head together. The wide FG-PPGN starts from ZINC on all six datasets. The wide source model uses AdamW with a peak learning rate of $4\times10^{-4}$ for up to 30 epochs. The development fits on the original downstream assignment use a peak rate of $3\times10^{-4}$ for up to 100 epochs and validation patience 20. [[2]][bickerton] [[9]][gomez]

GIN+RWSE provides the atom-level reference with random-walk inputs. It starts from ZINC on BACE, BBBP, Tox21, and HIV and from a random initialization on ClinTox and SIDER. We fit FG-PPGN and GIN+RWSE independently, select each checkpoint using validation ROC-AUC, and freeze both models. For the complementary predictions in Appendix B we report

$$
\widehat p_{ie}^{\rm FG+GIN}=\sigma\!\left(\frac{\ell_{{\rm FG},ie}+\ell_{{\rm GIN},ie}}{2}\right).
$$

Figure 2 follows FG-PPGN from molecular inputs through pretraining to endpoint prediction.

![Molecular graph and functional-group cores pass through four FG-PPGN layers and a molecular readout. The ZINC-250K encoder initializes a downstream model with a new assay head. A dashed branch shows optional evaluation with GIN+RWSE.](auto_explore/explore6/paper_experiments/figures/fg_pipeline.png)

**Figure 2. FG-PPGN pretraining and transfer.** (a) Matching colors identify each functional-group core in the molecule from Figure 1 and its block of ordered atom pairs. After four propagation layers, we sum diagonal and off-diagonal pair states separately and concatenate the two sums. (b) We pretrain the encoder on computed QED labels from ZINC-250K, then fine-tune it with a new head on the observed labels of each target dataset. The optional dashed path averages logits from independently fitted FG-PPGN and GIN+RWSE models before applying the sigmoid. [Vector PDF](auto_explore/explore6/paper_experiments/figures/fg_pipeline.pdf)

## 4. Experiments

### 4.1 Data and evaluation protocol

The ZINC-250K source scaffold split contains 199,564 training, 24,946 validation, and 24,945 test molecules. We evaluate transfer on six MoleculeNet classification datasets. The original downstream assignment uses an 80/10/10 Bemis–Murcko scaffold split. For the refits, we retain molecules with at most 100 atoms and exclude one ClinTox molecule whose dummy atom the baseline vocabulary cannot encode. All methods evaluated on a given refit use the same training, validation, and test molecules. Appendix A gives the cohort sizes and overlap with source training structures. [[1]][bemis] [[22]][wu]

Test scores on the original assignment informed model-family choices during development. We report those development fits separately in Appendix B. We also evaluate two additional assignments of the same compounds, A and B, with scaffold seeds 9137 and 12011. For each dataset and seed we generate 24 candidate allocations of whole scaffolds and select the one closest to the target split sizes and label proportions. Each scaffold belongs to one partition within an assignment. Test compounds can recur across assignments.

We select checkpoints by validation ROC-AUC. On each downstream split, we compute test ROC-AUC over observed labels for each endpoint and average the endpoints within a dataset. We report the mean of three training seeds (42, 43, and 44) and give each dataset equal weight in the six-dataset mean.

### 4.2 Learning the source property

The compact PPGN and FG-PPGN both have three pair layers, 72 pair channels, and 48 product channels. Adding group propagation increases the parameter count at this width and raises test ROC-AUC from 0.9374 to 0.9570 (Table 1). The wider FG-PPGN supplies the checkpoint used for downstream transfer. QED is computed from the molecular structure, so this comparison measures how well the encoders learn the source descriptor. Section 5.2 tests the value of this initialization on measured assay labels.

**Table 1. ZINC-250K test ROC-AUC for predicting QED ≥ 0.70.** Each row reports one source training run, with the checkpoint selected on the validation split. Parameter counts include the prediction head. [Source scores](artifacts/performance_results.csv) · [Wide FG-PPGN checkpoint metrics](auto_explore/explore6/artifacts/pretrain_large/fg_ppgn/metrics.json)

| Source encoder | State width | Parameters | ROC-AUC |
| --- | ---: | ---: | ---: |
| PPGN | 72 | 156,745 | 0.9374 |
| FG-PPGN | 72 | 293,068 | 0.9570 |
| FG-PPGN | 128 | 1,229,837 | 0.9738 |
| GIN+RWSE | 128 | 1,044,787 | 0.9956 |

### 4.3 Transfer across scaffold assignments

For each assignment, we initialize a new assay head and fit FG-PPGN and GIN+RWSE on the eligible training molecules. Both encoders use up to 20 epochs, two warm-up epochs, a peak learning rate of $3\times10^{-4}$ with cosine decay, gradient clipping at 5, and early stopping after six epochs without validation improvement. Table 2 reports the two additional assignments, and Table 3 gives the original assignment alongside public baselines.

**Table 2. Test ROC-AUC of the individual encoders on scaffold splits A and B.** The ± values in the last row are sample standard deviations of the six-dataset means across training seeds. [Per-dataset means and standard deviations](auto_explore/explore6/paper_experiments/results/tables/dataset_scores.csv)

| Dataset | A · GIN+RWSE | A · FG-PPGN | B · GIN+RWSE | B · FG-PPGN |
| --- | ---: | ---: | ---: | ---: |
| BACE | 0.8277 | 0.7525 | 0.8340 | 0.7730 |
| BBBP | 0.8262 | 0.8470 | 0.8344 | 0.8333 |
| Tox21 | 0.8213 | 0.7856 | 0.8297 | 0.7858 |
| ClinTox | 0.7302 | 0.8204 | 0.8864 | 0.8782 |
| HIV | 0.7850 | 0.7019 | 0.7894 | 0.6930 |
| SIDER | 0.5992 | 0.5544 | 0.5680 | 0.5203 |
| **Mean** | 0.7650 ± 0.0068 | 0.7436 ± 0.0115 | 0.7903 ± 0.0091 | 0.7473 ± 0.0183 |

GIN+RWSE has the higher six-dataset mean on both splits. On BBBP and ClinTox, FG-PPGN scores higher on A and the ordering reverses on B. Appendix B reports what happens when the two encoders are evaluated together.

### 4.4 Comparison with public molecular baselines

We reproduce Chemprop D-MPNN, AttrMasking, MGSSL, and MolCLR on the original scaffold assignment (Table 3). D-MPNN trains from scratch for 30 epochs. The public GIN-based baselines use up to 100 epochs. AttrMasking and MGSSL use their public pretrained weights and share the five-layer GIN row as their randomly initialized control. The first MolCLR row uses random initialization and the second uses the public pretrained checkpoint. The PPGN and FG-PPGN rows reuse the strongest complete configurations by equal-dataset mean from the two additional scaffold assignments in Table 5: matched-capacity scratch PPGN and QED-pretrained FG-PPGN, respectively. Each of these two rows averages the two assignments and three training seeds and is included as a cross-split reference rather than a like-for-like comparison with the original-assignment rows. GIN+RWSE uses the common-eligibility, 20-epoch Explore6 protocol. We also include our cross-model contrastive coordinate transfer (CCT) reference, which aligns a compact FG-PPGN with GIN+RWSE and fits a ridge correction to their combined predictions. [[10]][hu] [[21]][wang] [[24]][yang] [[25]][zhang]

**Table 3. Test ROC-AUC comparison.** Unless noted below, rows use the original scaffold assignment, the eligible cohorts in Table A1, and three training seeds. PPGN and FG-PPGN instead report the best complete PPGN and FG-PPGN configurations from Table 5, averaged over two additional scaffold assignments and three training seeds. Bold marks the highest displayed value in each column. [External baseline scores](auto_explore/explore6/paper_experiments/results/refitted/external_paired.csv) · [Encoder and CCT scores](auto_explore/explore6/paper_experiments/results/refitted/seed_scores.csv) · [Pair-encoder controls](auto_explore/explore6/paper_experiments/results/refitted/seed_scores.csv)

| Method | BACE | BBBP | Tox21 | ClinTox | HIV | SIDER | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D-MPNN | 0.8083 | 0.6959 | 0.7280 | 0.8758 | 0.7703 | 0.6243 | 0.7504 |
| GIN | 0.7598 | 0.7016 | 0.7142 | 0.5419 | 0.7519 | 0.5886 | 0.6763 |
| AttrMasking | 0.8191 | 0.7047 | 0.7542 | 0.6795 | 0.7573 | 0.6149 | 0.7216 |
| MGSSL | **0.8362** | 0.7083 | 0.7285 | 0.5958 | 0.7481 | **0.6322** | 0.7082 |
| MolCLR | 0.7966 | 0.7308 | 0.7322 | 0.5731 | 0.7477 | 0.6212 | 0.7003 |
| MolCLR | 0.8014 | 0.7107 | 0.7263 | 0.5804 | 0.7268 | 0.5960 | 0.6903 |
| PPGN | 0.6955 | 0.8108 | 0.7517 | 0.6033 | 0.6678 | 0.5277 | 0.6761 |
| GIN+RWSE | 0.8093 | 0.7119 | 0.7618 | 0.8555 | 0.7611 | 0.5948 | 0.7491 |
| FG-PPGN (Ours) | 0.7628 | **0.8401** | **0.7857** | 0.8493 | 0.6975 | 0.5373 | 0.7455 |
| CCT (Ours) | 0.8196 | 0.7363 | 0.7683 | **0.8886** | **0.7716** | 0.5998 | **0.7640** |

Among the original-assignment individual encoders, D-MPNN has the highest mean (0.7504). The CCT result (0.7640) uses both an atom encoder and a pair encoder. The cross-split FG-PPGN reference has a mean of 0.7455.

**Table 4. Coverage of downstream chemical types by the ZINC-250K pretraining set.** The second column is the percentage of downstream molecules for which every constituent element is represented in ZINC-250K. The ratio columns give the number of downstream-observed types also found in ZINC-250K over the total number of types observed in that downstream dataset.

| Dataset | Molecules with complete element coverage | Bond-type coverage | Functional-group and ring-fragment type coverage¹ |
| --- | ---: | ---: | ---: |
| BACE | 100.00% | 4/4 | 64/64 |
| BBBP | 99.07% | 4/4 | 81/81 |
| Tox21 | 97.03% | 4/4 | 84/84 |
| ClinTox | 98.03% | 4/5 | 81/81 |
| HIV | 95.41% | 4/5 | 85/85 |
| SIDER | 93.76% | 4/4 | 82/82 |

¹ Type coverage records presence only. It does not measure source frequency, local chemical context, motif co-occurrence, or scaffold similarity.

The high values in Table 4 show that most downstream chemical types occur somewhere in the source collection, but they do not establish distributional or task alignment. ClinTox and HIV each contain one downstream bond type absent from ZINC-250K, and 4.59% of HIV molecules contain at least one element not represented in the source. HIV is also strongly imbalanced: the original eligible test set contains 128 actives among 4,102 molecules. ClinTox is small, with 1,478 molecules and two endpoints, making its ROC-AUC sensitive to which labeled scaffolds enter each partition. SIDER has the lowest molecule-level element coverage (93.76%) and distributes 27 adverse-event endpoints over only 1,427 molecules. Its complete bond- and fragment-type coverage illustrates why binary type presence alone is insufficient: the relevant frequencies, arrangements, and biological contexts may still differ substantially.

The pretraining objective adds a second source of mismatch. QED rewards generic drug-likeness rather than clinical toxicity, antiviral activity, or adverse-event mechanisms. Those endpoints can depend on global scaffold context and biological interactions that are not determined by the presence of individual functional groups or ring fragments. Incomplete source coverage, small or imbalanced cohorts, and objective mismatch therefore provide plausible explanations for why FG-PPGN does not lead consistently on ClinTox, HIV, and SIDER. These observations are descriptive rather than causal.

## 5. Ablation Studies

### 5.1 Sensitivity to functional-group membership

We intervene on the development FG-PPGN checkpoints at inference, using the same molecules and weights for each comparison. We separately suppress group write-back, zero the attention value term while preserving each instance's residual state, permute the 29 type embeddings by a fixed reassignment of type IDs, or remap all group cores within a molecule through one atom permutation. The last intervention preserves group sizes, types, and overlap counts while changing both the pairs an instance reads and the pairs it updates.

Remapping the cores gives the largest decrease in mean ROC-AUC (−0.0046). Suppressing write-back changes the mean by −0.0029, suppressing attention by −0.0012, and permuting type IDs by +0.0006. The response varies by assay. Suppressing write-back lowers BACE by 0.0201 and raises ClinTox by 0.0177 (Figure 3). These measurements describe sensitivity at the fitted weights. A model trained throughout with a different membership rule could adapt to that rule.

![Changes in FG-PPGN ROC-AUC after four functional-group interventions.](auto_explore/explore6/paper_experiments/figures/group_interventions.png)

**Figure 3. Test-time interventions on FG-PPGN development checkpoints.** Each cell gives the change from the intact model in ROC-AUC percentage points, averaged over three seeds. The last column averages the six datasets. [Vector PDF](auto_explore/explore6/paper_experiments/figures/group_interventions.pdf)

### 5.2 Pair capacity and QED pretraining

Every downstream dataset has three pair-encoder controls trained from scratch on each additional split. All use four layers and the same labels, seeds, and checkpoint budget. The same-width PPGN uses 128 pair channels and 96 product channels. Widening it to 177 and 133, respectively, brings its one-endpoint parameter count within 165 of FG-PPGN, and the totals remain within 0.2% for the multi-endpoint tasks. A fourth condition initializes the same FG-PPGN from QED pretraining.

**Table 5. Pair-encoder controls on measured endpoints.** Each test ROC-AUC averages two additional scaffold assignments and three training seeds. Parameter counts use a one-endpoint head. The first three rows use random initialization. [Per-split and per-seed scores](auto_explore/explore6/paper_experiments/results/refitted/seed_scores.csv)

| Pair encoder | Parameters | BACE | BBBP | Tox21 | ClinTox | HIV | SIDER | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PPGN, same width | 647,169 | 0.6966 | 0.7826 | 0.7559 | 0.5659 | 0.6914 | 0.5323 | 0.6708 |
| PPGN, matched capacity | 1,229,672 | 0.6955 | 0.8108 | 0.7517 | 0.6033 | 0.6678 | 0.5277 | 0.6761 |
| FG-PPGN | 1,229,837 | 0.7207 | 0.8203 | 0.7629 | 0.5754 | 0.6769 | 0.5340 | 0.6817 |
| FG-PPGN, QED pretrained | 1,229,837 | **0.7628** | **0.8401** | **0.7857** | **0.8493** | **0.6975** | **0.5373** | **0.7455** |

After averaging the two assignments and three training seeds, randomly initialized FG-PPGN has a higher mean than capacity-matched PPGN on five of six datasets. Its equal-dataset mean is 0.6817 versus 0.6761. At fixed FG-PPGN architecture, QED initialization improves all six two-assignment dataset means and raises the equal-dataset mean to 0.7455. The per-assignment signs are mixed, including lower QED-initialized results on BACE A and SIDER B.

### 5.3 Cost of group propagation

We time the two 128-channel pair encoders in FP32 on one NVIDIA A100 80 GB. We sample 144 eligible HIV test molecules across three atom-count ranges, stratifying by group count within each range. Precomputed graphs are resident on the GPU. For each batch of eight, we synchronize the device and record twelve forward passes after four warm-up passes. The timings exclude preprocessing and host-to-device transfer.

**Table 6. Forward cost at fixed pair width.** Latency is the median time per molecule. Memory is the maximum incremental allocation above resident weights and inputs for a batch of eight.

| Atoms | PPGN (ms) | FG-PPGN (ms) | FG-PPGN memory (MiB) |
| --- | ---: | ---: | ---: |
| 1–23 | 0.27 | 0.65 | 18.6 |
| 24–39 | 0.32 | 0.69 | 50.6 |
| 40–100 | 0.78 | 1.23 | 245.6 |

In the largest measured size range, adding group propagation raises median latency from 0.78 to 1.23 ms per molecule. Both encoders retain the dense pair tensor.

## 6. Discussion

FG-PPGN lets a matched group pool the current states of its atom pairs and return a message to those same pairs after interacting with other groups. The tensor order stays fixed, so the comparison with a widened PPGN measures the effect of adding this route at nearly equal parameter count. Scratch FG-PPGN has a higher two-assignment mean on five of six datasets, while several split-level signs change. QED initialization gives a higher two-assignment mean on all six datasets at fixed FG-PPGN architecture. Determining whether group propagation increases the benefit of pretraining would also require pretraining the capacity-matched pair-only encoder.

The 29 SMARTS rules specify which atom sets receive this additional computation. Their inputs are two-dimensional bond graphs, and the assays evaluated here provide no direct measurements of functional-group interactions or conformations. The dense pair tensor also limits the molecular sizes we can evaluate. Our downstream results cover molecules with at most 100 atoms and scaffold partitions of existing benchmark collections. Testing prospective performance would require compounds collected at a later date. [[27]][sheridan]

## References

1. Bemis, G. W., and Murcko, M. A. (1996). The properties of known drugs. 1. Molecular frameworks. *Journal of Medicinal Chemistry*. [Article][bemis]
2. Bickerton, G. R., Paolini, G. V., Besnard, J., Muresan, S., and Hopkins, A. L. (2012). Quantifying the chemical beauty of drugs. *Nature Chemistry*. [Article][bickerton]
3. Bouritsas, G., Frasca, F., Zafeiriou, S., and Bronstein, M. M. (2023). Improving graph neural network expressivity via subgraph isomorphism counting. *IEEE Transactions on Pattern Analysis and Machine Intelligence*. [Article][bouritsas]
4. Chen, F., Park, J., and Park, J. (2021). A molecular hyper-message passing network with functional group information. *arXiv:2106.01028*. [Preprint][chen]
5. Dwivedi, V. P., Luu, A. T., Laurent, T., Bengio, Y., and Bresson, X. (2022). Graph neural networks with learnable structural and positional representations. *ICLR*. [Paper][dwivedi]
6. Ertl, P. (2017). An algorithm to identify functional groups in organic molecules. *Journal of Cheminformatics*. [Article][ertl]
7. Fang, Y., et al. (2023). Knowledge graph-enhanced molecular contrastive learning with functional prompt. *Nature Machine Intelligence*. [Article][fang]
8. Gilmer, J., Schoenholz, S. S., Riley, P. F., Vinyals, O., and Dahl, G. E. (2017). Neural message passing for quantum chemistry. *ICML*. [Paper][gilmer]
9. Gómez-Bombarelli, R., et al. (2018). Automatic chemical design using a data-driven continuous representation of molecules. *ACS Central Science*. [Article][gomez]
10. Hu, W., et al. (2020). Strategies for pre-training graph neural networks. *ICLR*. [Paper][hu]
11. Kuhn, B., Mohr, P., and Stahl, M. (2010). Intramolecular hydrogen bonding in medicinal chemistry. *Journal of Medicinal Chemistry*. [Article][kuhn]
12. Liu, S., Wang, H., Liu, W., Lasenby, J., Guo, H., and Tang, J. (2022). Pre-training molecular graph representation with 3D geometry. *ICLR*. [Paper][liu]
13. Luo, Y., Shi, L., and Wu, X.-M. (2025). Can classic GNNs be strong baselines for graph-level tasks? Simple architectures meet excellence. *ICML*. [Paper][luo]
14. Maron, H., Ben-Hamu, H., Serviansky, H., and Lipman, Y. (2019). Provably powerful graph networks. *NeurIPS*. [Paper][maron]
15. Modelli, A., Scagnolari, F., and Distefano, G. (1999). Effect of intramolecular hydrogen bonding on the empty level structure of gas-phase salicylaldehyde: Electron affinities and anion yield upon electron impact. *Chemical Physics*. [Article][modelli]
16. Morris, C., et al. (2019). Weisfeiler and Leman go neural: Higher-order graph neural networks. *AAAI*. [Paper][morris]
17. Papadatos, G., et al. (2010). Lead optimization using matched molecular pairs: Inclusion of contextual information for enhanced prediction of hERG inhibition, solubility, and lipophilicity. *Journal of Chemical Information and Modeling*. [Article][papadatos]
18. Rong, Y., et al. (2020). Self-supervised graph transformer on large-scale molecular data. *NeurIPS*. [Paper][rong]
19. Stärk, H., et al. (2022). 3D Infomax improves GNNs for molecular property prediction. *ICML*. [Paper][stark]
20. Tian, Y., Krishnan, D., and Isola, P. (2020). Contrastive representation distillation. *ICLR*. [Paper][tian]
21. Wang, Y., Wang, J., Cao, Z., and Barati Farimani, A. (2022). Molecular contrastive learning of representations via graph neural networks. *Nature Machine Intelligence*. [Article][wang]
22. Wu, Z., et al. (2018). MoleculeNet: A benchmark for molecular machine learning. *Chemical Science*. [Article][wu]
23. Xu, K., Hu, W., Leskovec, J., and Jegelka, S. (2019). How powerful are graph neural networks? *ICLR*. [Paper][xu]
24. Yang, K., et al. (2019). Analyzing learned molecular representations for property prediction. *Journal of Chemical Information and Modeling*. [Article][yang]
25. Zhang, Z., Liu, Q., Wang, H., Lu, C., and Lee, C.-K. (2021). Motif-based graph self-supervised learning for molecular property prediction. *NeurIPS*. [Paper][zhang]
26. Saito, T., and Rehmsmeier, M. (2015). The precision–recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*. [Article][saito]
27. Sheridan, R. P. (2013). Time-split cross-validation as a method for estimating the goodness of prospective prediction. *Journal of Chemical Information and Modeling*. [Article][sheridan]

[bemis]: https://doi.org/10.1021/jm9602928
[bickerton]: https://www.nature.com/articles/nchem.1243
[bouritsas]: https://doi.org/10.1109/TPAMI.2022.3154319
[chen]: https://arxiv.org/abs/2106.01028
[dwivedi]: https://arxiv.org/abs/2110.07875
[ertl]: https://doi.org/10.1186/s13321-017-0225-z
[fang]: https://doi.org/10.1038/s42256-023-00654-0
[gilmer]: https://proceedings.mlr.press/v70/gilmer17a.html
[gomez]: https://doi.org/10.1021/acscentsci.7b00572
[hu]: https://arxiv.org/abs/1905.12265
[kuhn]: https://doi.org/10.1021/jm100087s
[liu]: https://arxiv.org/abs/2110.07728
[luo]: https://proceedings.mlr.press/v267/luo25h.html
[maron]: https://proceedings.neurips.cc/paper/2019/file/bb04af0f7ecaee4aae62035497da1387-Paper.pdf
[modelli]: https://doi.org/10.1016/S0301-0104(99)00252-9
[morris]: https://arxiv.org/abs/1810.02244
[papadatos]: https://doi.org/10.1021/ci100258p
[rong]: https://proceedings.neurips.cc/paper/2020/hash/94aef38441efa3380a3bed3faf1f9d5d-Abstract.html
[stark]: https://proceedings.mlr.press/v162/stark22a.html
[tian]: https://arxiv.org/abs/1910.10699
[wang]: https://www.nature.com/articles/s42256-022-00447-x
[wu]: https://doi.org/10.1039/C7SC02664A
[xu]: https://arxiv.org/abs/1810.00826
[yang]: https://doi.org/10.1021/acs.jcim.9b00237
[zhang]: https://proceedings.neurips.cc/paper/2021/hash/85267d349a5e647ff0a9edcb5ffd1e02-Abstract.html

[saito]: https://doi.org/10.1371/journal.pone.0118432
[sheridan]: https://doi.org/10.1021/ci400084k

## Appendix A. Downstream cohorts

**Table A1. Cohorts on the original scaffold assignment.** The last column counts molecules matched by at least one of the 29 rules before eligibility filtering. An otherwise eligible molecule with zero matches receives the pair-only update.

| Dataset | Target | Endpoints | Original train / val / test | Eligible train / val / test | With a group / total |
| --- | --- | ---: | ---: | ---: | ---: |
| BACE | BACE-1 inhibition | 1 | 1,210 / 151 / 152 | 1,210 / 151 / 152 | 1,513 / 1,513 |
| BBBP | Blood–brain barrier penetration | 1 | 1,631 / 204 / 204 | 1,631 / 202 / 203 | 1,998 / 2,039 |
| Tox21 | Nuclear receptor and stress assays | 12 | 6,258 / 782 / 783 | 6,258 / 779 / 778 | 7,295 / 7,823 |
| ClinTox | FDA approval and clinical toxicity | 2 | 1,182 / 148 / 148 | 1,175 / 146 / 147 | 1,433 / 1,478 |
| HIV | HIV activity | 1 | 32,895 / 4,112 / 4,112 | 32,813 / 4,100 / 4,102 | 40,347 / 41,119 |
| SIDER | Adverse drug reaction categories | 27 | 1,141 / 143 / 143 | 1,113 / 135 / 132 | 1,358 / 1,427 |

We checked for source exposure by matching stored SMILES strings in each downstream test set against the ZINC training partition. BACE and BBBP each have zero exact matches across all three assignments. The largest count is 13 of 4,102 HIV test molecules on the original assignment. The reported scores include these molecules. [Overlap counts by dataset and assignment](auto_explore/explore6/paper_experiments/results/chemistry/refitted/source_overlap.csv)

The HIV test set on the original assignment contains 128 actives among 4,102 molecules. As a check on ranking under this imbalance, average precision for FG-PPGN and GIN+RWSE is 0.2150 and 0.2519 on the original refit, 0.2486 and 0.3598 on A, and 0.1751 and 0.3419 on B. [[26]][saito] [Endpoint scores](auto_explore/explore6/paper_experiments/results/refitted/endpoints.csv)

## Appendix B. Complementary predictions

**Table B1. Six-dataset mean test ROC-AUC.** FG-PPGN + GIN averages the logits of the independently fitted encoders as in Section 3.4. The development fits used the full original training and validation partitions and were scored on the eligible test molecules. The original refit applies eligibility to training and validation as well and uses the same 20-epoch budget as A and B. For comparison, averaging two GIN+RWSE models on the development assignment gives 0.7774 across the three distinct pairs of training seeds. [Development scores by seed](auto_explore/explore6/paper_experiments/results/archive/seed_scores.csv) · [Refit scores by seed](auto_explore/explore6/paper_experiments/results/refitted/seed_scores.csv)

| Assignment | FG-PPGN | GIN+RWSE | FG-PPGN + GIN | CCT (Ours) |
| --- | ---: | ---: | ---: | ---: |
| Original, development | 0.7279 | 0.7660 | 0.7792 | 0.7736 |
| Original, refit | 0.7100 | 0.7491 | 0.7597 | 0.7640 |
| A | 0.7436 | 0.7650 | 0.7813 | 0.7736 |
| B | 0.7473 | 0.7903 | 0.8017 | 0.7950 |

For paired 95% intervals, we resample whole test scaffolds within each dataset 2,000 times. Each draw uses the same molecules across methods and training seeds and omits endpoints with only one observed class. Conditional on the fitted checkpoints, the mean differences between FG-PPGN + GIN and GIN+RWSE are +0.0106 [−0.0027, 0.0267] on the original refit, +0.0163 [0.0039, 0.0304] on A, and +0.0114 [0.0019, 0.0233] on B. The corresponding intervals against CCT include zero on all three assignments. [Split-wise paired intervals](auto_explore/explore6/paper_experiments/results/frozen/macro_intervals.csv)

## Appendix C. Reproducibility

The experiment package provides scaffold assignments, training seeds, and hyperparameters for the downstream refits. It includes per-molecule predictions and commands to reproduce the result tables and plots. [Experiment protocol](auto_explore/explore6/paper_experiments/protocol.json) · [Reproduction guide](auto_explore/explore6/paper_experiments/README.md#reproduction)
