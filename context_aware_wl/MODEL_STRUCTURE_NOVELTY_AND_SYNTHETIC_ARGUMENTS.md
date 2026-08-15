# Context-Aware WL-SVM: Structure, Relatives, Novelty, and Synthetic Arguments

Last updated: 2026-07-25 UTC.

This note explains the new isolated model in `context_aware_wl/`, compares it
with the older `GIN+WLCL` model and the external baselines, identifies its three
closest methodological relatives, and gives several simple synthetic arguments
for why the context-aware design can be strictly stronger than the closest
fixed-substructure alternatives in some regimes.

## 1. One-Sentence Summary

The new model is a **context-aware WL soft-matching graph kernel** followed by a
`precomputed` SVM:

```text
graph
  -> 1-WL / 2-WL color-count features
  -> graph-conditioned color representation z_{c,G}
  -> graph-graph kernel matrix K(G_i, G_j)
  -> SVC(kernel="precomputed")
  -> predicted class vector
```

It is not a GNN encoder and it is not standard contrastive learning. It is a
kernel method whose main novelty is that the representation of a WL color is not
global:

```text
same color c can have different vectors in different graphs:

z_{c,G_1} != z_{c,G_2}
```

## 2. Model Structure

### 2.1 Input and WL Features

For each graph `G`, the model first constructs WL color-count features.

For a WL order `r in {1, 2}` and depth `h`, each graph becomes a sparse
histogram:

```text
h_G(c) = count of WL color c in graph G
```

The implementation supports:

- 1-WL features.
- 2-WL features.
- dataset-specific node-label masks.
- a searched mixture between 1-WL and 2-WL.

The old hard WL kernel would compare colors only by exact identity:

```text
s(c_i, c_j) = 1[c_i = c_j]
```

The new kernel replaces this hard identity test with a graph-conditioned soft
matching score.

### 2.2 Base Color Embeddings

Each WL color gets a base vector:

```text
e_c in R^d
```

There are two main base modes:

| Base mode | Meaning |
|---|---|
| `random` | random unit vectors for WL colors |
| `cooccur` | old co-occurrence-trained soft WL color vectors |

The important point is that `e_c` is only the starting point. The final color
representation also depends on the graph where the color appears.

### 2.3 Context for a Color Inside a Graph

For a color `c` inside graph `G`, the context is the distribution of the other
WL colors in the same graph. The code uses a leave-one-color-out style context:

```text
S_G = sum_d h_G(d) e_d
T_G = sum_d h_G(d)

context_{G,-c}
  = normalize((S_G - h_G(c) e_c) / (T_G - h_G(c)))
```

If the graph contains only that color, the implementation falls back to the
whole-graph average.

Intuition:

```text
context_{G,-c} answers:
"When this color appears in this graph, what other WL colors surround it at the
graph-pattern level?"
```

This is graph-level context, not local message passing. It depends on the WL
color distribution of the current graph.

### 2.4 Scalar Features

The model also injects five scalar statistics for color `c` in graph `G`:

```text
scalar(c,G) =
  [
    WL round,
    log count,
    graph-local proportion,
    IDF rarity,
    graph mass
  ]
```

These five scalars are randomly projected to the same dimension as `e_c`. In the
implementation:

```text
scalar_context = scalar(c,G) @ R
```

where `R` is a fixed random projection matrix.

### 2.5 Context-Aware Color Token

The final color token is:

```text
z_{c,G} =
  normalize(
      e_c
    + lambda * context_{G,-c}
    + rho * scalar(c,G)R
  )
```

Here:

| Symbol | Implementation field | Meaning |
|---|---|---|
| `lambda` | `context_weight` | how strongly same-graph color context changes the color vector |
| `rho` | `scalar_weight` | how strongly scalar metadata changes the color vector |

The key design choice is the `G` in `z_{c,G}`. A classical WL kernel, a
fixed-substructure embedding model, or a normal soft WL embedding would use one
global representation for `c`. We instead allow `c` to have a different role in
each graph.

### 2.6 Graph Representation and Kernel

For one WL order, the graph representation is:

```text
s_G = normalize(sum_c w_G(c) z_{c,G})
```

where `w_G(c)` is usually the color count, optionally modified by IDF and
`count_power`.

The graph-graph kernel is:

```text
K_context(G,H) = s_G^T s_H
```

Then the code rescales it to `[0,1]`:

```text
K = (K_context + 1) / 2
```

For the SVM search, the final kernel can combine 1-WL, 2-WL, hard WL, and a
kernel sharpening exponent:

```text
K_context_mix = normalize(w1 * K_1WL_context + (1 - w1) * K_2WL_context)
K_hard_mix    = normalize(w1 * K_1WL_hard    + (1 - w1) * K_2WL_hard)

K_final = normalize((1 - context_blend) * K_context_mix
                    + context_blend * K_hard_mix)

K_final = K_final ** gamma
```

Then:

```text
SVC(kernel="precomputed", C=C)
```

The output of the kernel stage is an `N x N` Gram matrix. The final output of
the SVM is a class vector:

```text
pred.shape = (num_test_graphs,)
```

## 3. Variants Currently Implemented

| Variant | Base vectors | IDF/count weighting | Old soft blend | Intuition |
|---|---|---|---|---|
| `ca_random_graph` | random | no IDF, count power 1.0 | no | pure context-aware WL kernel with random base colors |
| `ca_cooccur_graph` | co-occurrence-trained | no IDF, count power 1.0 | no | graph-conditioned version of old soft color embeddings |
| `ca_tfidf_cooccur` | co-occurrence-trained | IDF, count power 0.75 | no | stronger rarity and graph-context weighting |
| `ca_cooccur_blend` | co-occurrence-trained | IDF, count power 0.75 | yes | context-aware kernel blended with old co-occurrence soft kernel |

## 4. Difference from the Old GIN+WLCL Model

The older model in `scripts/train_gin_gine_wl_node_labels.py` is a neural
classifier:

```text
graph
  -> GIN/GINE/DGCNN encoder
  -> graph embedding
  -> supervised class logits
  + WL-guided contrastive regularization during training
```

The WL kernel in `GIN+WLCL` is used as a training signal. It shapes the GNN
embedding space through a loss such as:

```text
L_total = CE(y_hat, y) + lambda_contrastive * L_WLCL
```

The new model is different:

```text
graph
  -> context-aware WL kernel matrix
  -> SVM
```

Main differences:

| Aspect | Old `GIN+WLCL` | New context-aware WL-SVM |
|---|---|---|
| Main classifier | neural GIN/GINE/DGCNN | precomputed-kernel SVM |
| Main representation | learned graph embedding from GNN | graph-graph kernel matrix |
| WL role | contrastive regularizer / auxiliary affinity | the primary graph similarity |
| Color representation | hard or global soft WL color embeddings | graph-conditioned `z_{c,G}` |
| Training | end-to-end supervised neural training | kernel computation plus SVM fitting |
| Output before classifier | graph embedding / logits | Gram matrix `K(G_i,G_j)` |
| Is it contrastive learning? | yes, in the WLCL loss sense | not primarily; only some base vectors may use co-occurrence training |

The old model asks:

```text
"Can a GNN learn graph embeddings whose pairwise geometry respects WL affinity?"
```

The new model asks:

```text
"Can we directly build a stronger WL graph kernel by letting each color's meaning
depend on its graph context?"
```

## 5. Difference from Other Compared Models

### 5.1 GraphCL, HTML, SimGRACE

These are graph self-supervised or contrastive representation learning methods.
Their general pattern is:

```text
graph augmentations or perturbations
  -> GNN encoder
  -> contrastive/self-supervised objective
  -> graph embedding
  -> downstream classifier
```

Our model has no graph augmentations, no end-to-end GNN encoder, and no
contrastive graph-level pretraining objective in the final classifier. It
computes a kernel directly from WL-derived structural features.

### 5.2 GCN, GraphSAGE, GAT, GIN, PNA, DGCNN

These are neural graph encoders. They learn node or graph embeddings through
message passing and pooling. GIN is closely connected to 1-WL expressivity, but
its representation is learned through neural training.

Our model is closer to classical graph kernels:

```text
hand-designed structural map
  -> graph-graph similarity
  -> SVM
```

### 5.3 NGNN, PPGN-style, GSN-style

These models increase structural expressivity by changing the neural architecture
or adding structural features. They still produce graph embeddings through a
neural model.

Our model increases expressivity differently: it does not add a more powerful
message-passing architecture, but makes WL color matching context-dependent.

### 5.4 DGK+SVM

DGK-style models are the closest among the comparison baselines because they
also use substructures and an SVM. The local `DGK+SVM` baseline represents
graphs with rooted-subgraph or WL-style feature dictionaries and then applies an
SVM.

Key difference:

```text
DGK-style:
  substructure/color has one global representation

Context-aware WL-SVM:
  same color can have graph-specific representations z_{c,G}
```

DGK asks whether two graphs contain similar substructures. Our method also asks
whether those substructures play similar graph-level roles.

## 6. Closest Methodological Relatives

This section uses "closest" in the methodological sense, not necessarily in code
lineage. If we include this repository only, `GIN+WLCL` is the engineering
parent. In the literature, the three closest relatives are the following.

### 6.1 Weisfeiler-Lehman Subtree Kernel

Reference: [Shervashidze et al., 2011, Weisfeiler-Lehman Graph Kernels](https://jmlr.org/papers/v12/shervashidze11a.html).

Why it is close:

- Both start from WL color refinement.
- Both represent graphs through WL color counts.
- Both naturally feed an SVM through a graph kernel.

Why ours differs:

- WL subtree kernel matches colors by equality.
- Our kernel matches colors softly through `z_{c,G}^T z_{d,H}`.
- Our color vector depends on graph context, not only on color identity.

### 6.2 Deep Graph Kernels

Reference: [Yanardag and Vishwanathan, 2015, Deep Graph Kernels](https://dl.acm.org/doi/10.1145/2783258.2783417).

Why it is close:

- Deep Graph Kernels learn latent representations of graph substructures.
- The learning is inspired by distributional co-occurrence ideas.
- The learned substructure embeddings are used inside graph kernels.

Why ours differs:

- Deep Graph Kernels learn a global embedding for each substructure.
- Our model uses a global base vector only as a starting point.
- The final token is `z_{c,G}`, so the same color/substructure can be
  disambiguated by the current graph.

### 6.3 Wasserstein / Assignment Variants of WL Kernels

Representative references:

- [Togninalli et al., 2019, Wasserstein Weisfeiler-Lehman Graph Kernels](https://arxiv.org/abs/1906.01277).
- [Kriege et al., 2016, Weisfeiler-Lehman Optimal Assignment Kernel](https://arxiv.org/abs/1606.01141).

Why they are close:

- They move beyond pure histogram dot products.
- They compare distributions or assignments of WL-derived parts.
- They are graph-kernel methods, not ordinary GNN classifiers.

Why ours differs:

- WWL/assignment methods usually compare node or part distributions using a
  fixed ground metric or assignment scheme.
- Our method changes the part representation itself according to graph context.
- Soft matching comes from graph-conditioned color tokens, not only from optimal
  transport or assignment over fixed tokens.

## 7. Why This Model Is Novel

The novelty is not "WL plus SVM" by itself. That part is classical. The novelty
is the combination of the following choices.

### 7.1 Graph-Conditioned Color Semantics

Classical WL kernels:

```text
c means the same thing everywhere.
```

Deep Graph Kernels:

```text
c has a learned global vector e_c.
```

Our model:

```text
c has a graph-specific vector z_{c,G}.
```

This is the central idea. It turns a color from a fixed symbol into a
contextualized structural role.

### 7.2 Leave-One-Color-Out Context

The context for `c` is built from the other colors in the same graph. This avoids
the trivial solution where a high-frequency color only sees itself:

```text
context_{G,-c} = graph context excluding c's own mass
```

This is important when one dominant color appears in many graphs but its
companions distinguish the class.

### 7.3 Soft Matching Between Different Colors

The graph kernel can give positive score to `c != d`:

```text
sim(c in G, d in H) = z_{c,G}^T z_{d,H}
```

This helps when two WL colors have different IDs but appear in similar
structural roles.

### 7.4 Hybrid Hard/Context Kernel

The search can blend context-aware similarity with the hard WL kernel:

```text
K_final = (1 - beta) K_context + beta K_hard
```

This is not just a soft replacement. It can preserve exact WL identity when that
signal is useful, while adding context-aware role similarity when exact matching
is too rigid.

### 7.5 Important Limitation

This model is not a universal graph isomorphism upgrade. If two graphs have
identical selected WL color-count features for both 1-WL and 2-WL, then this
implementation will usually represent them identically. The gain is not from
seeing arbitrary graph information beyond the chosen WL features. The gain is
from using those WL features in a more nonlinear and context-sensitive way.

## 8. Synthetic Arguments for Advantage

The constructions below are not claims that the new model dominates every graph
kernel or every GNN. They show concrete regimes where the context-aware design
has a structural advantage over fixed histogram or fixed-substructure embedding
methods.

### 8.1 Rare-Context Amplification

Consider two classes of graphs represented by WL colors. Let `x` be a very
frequent background color, and let `a` or `b` be a rare but class-defining
companion color.

Positive graphs:

```text
G+ = M copies of x + 1 copy of a
```

Negative graphs:

```text
G- = M copies of x + 1 copy of b
```

Assume orthonormal base vectors `e_x`, `e_a`, `e_b`.

#### Hard WL / fixed bag representation

A normalized hard histogram representation is approximately:

```text
u+ = normalize(M e_x + e_a)
u- = normalize(M e_x + e_b)
```

Their cosine similarity is:

```text
u+^T u- = M^2 / (M^2 + 1) -> 1 as M -> infinity
```

So as the background color dominates, the two classes become almost
indistinguishable to a normalized fixed-count kernel.

#### Context-aware representation

For the dominant color `x`, the leave-one-color-out context is:

```text
context_{G+,-x} = e_a
context_{G-,-x} = e_b
```

Thus the dominant token becomes:

```text
z_{x,G+} = normalize(e_x + lambda e_a)
z_{x,G-} = normalize(e_x + lambda e_b)
```

Since the graph is dominated by `x`, the graph representation is approximately
these two vectors. Their similarity is:

```text
z_{x,G+}^T z_{x,G-} = 1 / (1 + lambda^2)
```

This is bounded away from 1 for any fixed `lambda > 0`. Therefore the
context-aware model keeps a constant separation margin even when `M` grows.

Interpretation:

```text
The rare companion color changes the meaning of the dominant color.
```

This is exactly the kind of signal a fixed histogram or fixed global
substructure embedding tends to dilute.

### 8.2 Same Color, Different Role

Now suppose the same WL color `x` appears in both classes, but its graph-level
role differs.

Positive:

```text
M copies of x + class-context color a
```

Negative:

```text
M copies of x + class-context color b
```

Any model that gives `x` one global vector must use the same contribution for
the `M` copies of `x` in both classes. As `M` grows, this shared contribution
dominates the representation.

Our model gives:

```text
z_{x,G+} = normalize(e_x + lambda e_a)
z_{x,G-} = normalize(e_x + lambda e_b)
```

Therefore the most frequent color becomes class-informative. This is a
contextual disambiguation effect:

```text
same color ID, different graph role
```

This is the cleanest synthetic explanation for why the model can beat
DGK-style fixed substructure representations on datasets where a recurring WL
pattern changes meaning depending on its molecular or graph-level environment.

### 8.3 Different Color IDs, Similar Role

Hard WL matching gives zero direct similarity to different colors:

```text
1[c = d] = 0 if c != d
```

Suppose two colors `a` and `b` are different IDs but play equivalent roles:

```text
a appears with context P
b appears with context P
```

In a hard WL kernel, `a` in one graph and `b` in another graph do not match.

In the context-aware model:

```text
z_{a,G} = normalize(e_a + lambda P)
z_{b,H} = normalize(e_b + lambda P)
```

If the shared context term is strong, then:

```text
z_{a,G}^T z_{b,H} > 0
```

Thus the model can identify role similarity even when finite WL refinement
assigns different color IDs.

### 8.4 Why This Is Not Just an RBF Trick

An RBF SVM over fixed histogram features can sometimes recover nonlinear
boundaries. However, in the rare-context construction above, the distance
between normalized fixed representations shrinks as the background count `M`
grows:

```text
||u+ - u-|| = O(1/M)
```

So an RBF kernel must use an increasingly sharp bandwidth to preserve the class
difference. A single global bandwidth then becomes fragile across graph sizes.

The context-aware representation changes the feature geometry before the SVM:

```text
||z_{x,G+} - z_{x,G-}|| = Omega(1)
```

So the class difference remains visible to a standard kernel machine without
requiring graph-size-specific bandwidth tuning.

### 8.5 Relation to 1-WL and 2-WL

The model also searches a mixture:

```text
w1 * 1-WL + (1 - w1) * 2-WL
```

This gives a second, simpler advantage. If the discriminative pattern is
invisible to selected 1-WL colors but visible in 2-WL pair colors, a setting
like `w1 = 0` can use the 2-WL signal directly. The novelty is not merely using
2-WL; the novelty is applying the same context-aware token idea to both 1-WL and
2-WL kernels.

## 9. Current Empirical Evidence in This Repository

The current completed comparison is in:

```text
context_aware_wl/COMPLETED_PERFORMANCE_COMPARISON.md
```

The best completed context-aware results currently beat the best non-context
baseline in the repo on six of the seven listed datasets, with `IMDB-BINARY`
slightly below the previous WLCL best:

| Dataset | Context-aware WL-SVM best | Best non-context baseline | Delta |
|---|---:|---:|---:|
| MUTAG | 0.9094 +/- 0.0223 | GraphCL 0.8936 | +0.0158 |
| PTC_MR | 0.7064 +/- 0.0344 | SimGRACE 0.6248 | +0.0816 |
| ENZYMES | 0.5983 +/- 0.0266 | GIN+soft WLCL 0.3267 +/- 0.0335 | +0.2716 |
| IMDB-BINARY | 0.7470 +/- 0.0075 | GIN+soft WLCL 0.7510 +/- 0.0275 | -0.0040 |
| BZR | 0.9012 +/- 0.0078 | DGK+SVM 0.8495 +/- 0.0257 | +0.0517 |
| COX2 | 0.8501 +/- 0.0150 | GIN+soft WLCL 0.8009 +/- 0.0192 | +0.0492 |
| DHFR | 0.8598 +/- 0.0283 | DGK+SVM 0.8148 +/- 0.0321 | +0.0450 |

## 10. Suggested Naming

Good names:

```text
Context-Aware WL Soft-Matching Kernel
Context-Aware WL-SVM
Graph-Conditioned WL Color Kernel
```

Less accurate:

```text
contrastive learning
GNN
graph embedding model
```

The phrase "contrastive" can be mentioned only for the optional co-occurrence
base vectors inherited from the older soft WL component. The final classifier is
kernel-SVM based.

## 11. References

- N. Shervashidze et al. [Weisfeiler-Lehman Graph Kernels](https://jmlr.org/papers/v12/shervashidze11a.html), JMLR 2011.
- P. Yanardag and S. V. N. Vishwanathan. [Deep Graph Kernels](https://dl.acm.org/doi/10.1145/2783258.2783417), KDD 2015.
- M. Togninalli et al. [Wasserstein Weisfeiler-Lehman Graph Kernels](https://arxiv.org/abs/1906.01277), NeurIPS 2019.
- N. M. Kriege et al. [On Valid Optimal Assignment Kernels and Applications to Graph Classification](https://arxiv.org/abs/1606.01141), NeurIPS 2016.
- K. Xu et al. [How Powerful are Graph Neural Networks?](https://arxiv.org/abs/1810.00826), ICLR 2019.
- Y. You et al. [Graph Contrastive Learning with Augmentations](https://arxiv.org/abs/2010.13902), NeurIPS 2020.
