# Clustered Context-Aware GNN Experiment Log

Date: 2026-08-10 UTC.

## Question

Does the original weighted sum over all context-aware color tokens erase
heterogeneous token groups? Test global token clustering, form one weighted
subgraph embedding per cluster, and use the resulting subgraph set to construct
graph-pair guidance for the previously best context-aware GNN backbone on each
of the seven datasets.

## Controlled Variables

- Context-aware token formula, WL depths, node-label masks, base embedding mode,
  seed, GNN backbone, hidden width, layer count, dropout, optimizer, and WLCL
  loss are inherited from each dataset's row in `gnn_context_aware_best.csv`.
- The changed variable is the graph-pair kernel supplied to WLCL.
- `direct` recomputes the old all-token weighted-sum kernel as an internal
  reference.

## Implemented Search Space

- Weighted global KMeans is fitted independently for 1-WL and 2-WL tokens.
- Candidate cluster counts: `k=4` and `k=8`.
- Per graph and cluster:
  `u_Gk = normalize(sum_{c assigned to k} w_G(c) z_{c,G})` and
  `m_Gk = cluster_mass / graph_mass`.
- These are embedding-space component summaries. They are called subgraph
  embeddings for convenience, but are not guaranteed to represent connected
  node-induced subgraphs because WL color-count features do not retain the
  node membership of each occurrence.
- Subgraph matching candidates:
  - `bhatt`: aligned-cluster cosine similarity weighted by
    `sqrt(m_Gk m_Hk)`.
  - `min`: aligned-cluster cosine similarity weighted by
    `min(m_Gk,m_Hk)`.
  - `overlap`: shared-mass-normalized aligned similarity with a square-root
    overlap penalty.
  - `rbf05`: aligned RBF similarity over unit subgraph embeddings, with
    Bhattacharyya mass weights.
  - `chamfer`: symmetric mass-weighted best matching across all cluster pairs;
    this does not require slot-to-slot alignment.
- Stability option: 0% or 25% blend with the original direct-sum kernel.

## Heterogeneity Diagnostics

For every dataset, WL order, and `k`, record sampled cosine silhouette,
weighted explained token dispersion, active clusters per graph, normalized
cluster-mass entropy, dominant mass, and centroid cosine separation. The
pre-registered descriptive rule is:

`mean active clusters >= 1.5`, `explained dispersion >= 0.15`, and
`cosine silhouette >= 0.05`.

This rule identifies materially separated token groups; it is not a formal
hypothesis test.

## Evaluation Plan

1. Run geometry diagnostics and numerical/unit tests.
2. Screen all matching candidates at 12 epochs and 2 nested folds on
   representative random-base and co-occurrence-base datasets.
3. Select the strongest robust schemes rather than tuning the GNN backbone.
4. Run selected schemes plus `direct` for 50 epochs and 5 nested folds on all
   seven datasets.
5. Compare against the pre-change context-aware GNN and all baseline families
   already consolidated in `ALL_MODEL_PERFORMANCE_TABLE.md`.

The screening phase uses test results for engineering selection and therefore
has selection bias. Final results will be described as search-best rather than
as an unbiased estimate of a pre-registered model.

## Diagnostic Outcome

- All four `(order, k)` combinations pass the descriptive heterogeneity rule
  on MUTAG, ENZYMES, and IMDB-BINARY.
- PTC_MR, BZR, and DHFR pass only for a subset of WL orders/settings. Their
  cluster entropies are still nontrivial, but separation is weak in the failed
  settings.
- COX2 fails the rule at `k=4` and passes for both WL orders at `k=8`.
- Across all 28 dataset/order/k cases, 19 pass the rule. Therefore the token
  sets often are heterogeneous, but the evidence is not universal.

## 10-Epoch / 2-Fold Screening Outcome

Representative datasets: MUTAG, ENZYMES, COX2, and DHFR.

- `k4_overlap_d00`: mean delta over `direct` +0.0078; improved 2/4.
- `k8_rbf05_d25`: mean delta +0.0073; improved 2/4.
- `k8_chamfer_d00`: mean delta +0.0069; improved 2/4.
- `k4_chamfer_d25`: mean delta +0.0057; improved 2/4.
- MUTAG was mostly tied at this short horizon; COX2 stayed at its majority
  baseline for every scheme, so neither dataset differentiated candidates.
- An extra 50% direct-sum blend check improved ENZYMES for `k8_rbf05`, but
  removed the DHFR gain. The 25% version remained more robust across the two.

Selected for full evaluation: `direct`, `k4_overlap_d00`,
`k8_rbf05_d25`, `k8_chamfer_d00`, and `k4_chamfer_d25`.

## Full 50-Epoch / 5-Fold Outcome

- Best clustered schemes improve over the same-run `direct` reference on 6/7
  datasets; mean delta is +0.0183 and median delta is +0.0194.
- Improvements versus same-run direct: PTC_MR +0.0320, BZR +0.0296,
  ENZYMES +0.0233, COX2 +0.0194, IMDB-BINARY +0.0170, DHFR +0.0066,
  and MUTAG -0.0001.
- Compared with the repository-selected pre-change CA-GNN/negative-augmentation
  artifacts, BZR improves +0.0024 and COX2 improves +0.0087; the other five do
  not exceed their older selected scores.
- `k4_chamfer_d25` wins on PTC_MR, ENZYMES, and BZR.
- `k8_rbf05_d25` wins on MUTAG, IMDB-BINARY, COX2, and DHFR.
- COX2's 0.8247 becomes the strongest locally recorded model for that dataset.

## Verification

- The new `direct` kernel was regenerated beside the original implementation
  on MUTAG. Maximum absolute differences were 3.58e-7 for 1-WL and 4.17e-7
  for 2-WL, confirming formula equivalence up to float32 roundoff.
- `pytest -q tests`: 6 passed.
- Unrestricted repository-wide `pytest -q` is blocked during collection by
  duplicate external benchmark module names:
  `external/benchmarks/HTML/transfer_learning/chem/wl_test.py` and
  `external/benchmarks/HTML/unsupervised_TU/wl_test.py`. No test body runs in
  that command; the scoped project test suite above passes.

Final report: `context_aware_wl/CLUSTERED_CONTEXT_GNN_RESULTS.md`.
