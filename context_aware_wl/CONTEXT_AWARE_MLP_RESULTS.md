# Context-Aware WL + MLP Results

Date: 2026-08-09 UTC.

Goal: remove the GNN backbone and SVM classifier, keep the existing
context-aware color-token construction, and test how to turn color embeddings
into graph embeddings for an MLP.

## What Changed

- Added `context_aware_wl/run_context_aware_mlp_search.py`.
- The script reuses the previous context-aware token formula:
  `z_{c,G}=normalize(e_c + lambda ctx_{G,-c} + rho scalar(c,G))`.
- No GNN backbone is used.
- No SVM is used for classification. SVM results are used only to choose
  context/WL candidate settings for the search.
- MLP input is a fixed graph embedding built from the graph's context-aware
  color-token set.

## Search Space

- Context configs: top-1 and top-2 completed context-aware WL-SVM configs.
- Graph embedding recipes:
  - `sum_norm`: direct weighted sum of all color tokens. This is the reference
    version and may smooth away heterogeneous token groups.
  - `sum_stats`: direct sum plus scalar token-distribution stats.
  - `moments`: weighted sum/mean plus variance and range-style features.
  - `global_cluster_k4`: global KMeans over all context-aware color tokens,
    then per graph concatenate 4 cluster-wise subgraph embeddings.
  - `sum_global_cluster_k4`: direct sum plus 4 cluster-wise subgraph embeddings.
  - `sum_global_cluster_k8`: direct sum plus 8 cluster-wise subgraph embeddings.
  - `local_top3`: per-graph KMeans top-3 cluster embeddings. This is retained
    only as a reference because slots are local/mass-ranked, not globally
    aligned.
- MLP configs: 6 hidden/dropout/lr/weight-decay choices.
- Evaluation: 5-fold nested CV, seed `20260712`.
- Parallel run: GPUs 4/5/6/7 with 24 CPU threads per worker.

## Best Observed Results

Combined over:

- `context_aware_wl/runs/context_mlp_full_top1_default_20260809/`
- `context_aware_wl/runs/context_mlp_top2_default_20260809/`

| Dataset | Best Recipe | MLP | Context Config | Dim | Test Acc | Direct Sum Best | Delta |
|---|---|---|---|---:|---:|---:|---:|
| BZR | `moments` | `h256_128_d03_lr1e3_wd1e4` | `ca_random_graph`, h=4/3, mask=[] | 1038 | **0.8568 +/- 0.0262** | 0.8321 | +0.0247 |
| COX2 | `moments` | `h128_64_d03_lr1e3_wd1e3` | `ca_cooccur_graph`, h=3/2, mask=[] | 1038 | **0.7752 +/- 0.0177** | 0.7517 | +0.0235 |
| DHFR | `sum_global_cluster_k8` | `h64_d02_lr1e3_wd1e3` | `ca_cooccur_graph`, h=7/1, mask=[12,13,16,28,41,47,52] | 2334 | **0.8096 +/- 0.0266** | 0.7989 | +0.0106 |
| ENZYMES | `global_cluster_k4` | `h128_64_d05_lr5e4_wd1e2` | `ca_cooccur_graph`, h=3/1, mask=[] | 1046 | **0.4717 +/- 0.0314** | 0.4367 | +0.0350 |
| IMDB-BINARY | `sum_global_cluster_k4` | `h128_64_d03_lr1e3_wd1e3` | `ca_cooccur_graph`, h=2/2, mask=[] | 1302 | **0.7310 +/- 0.0180** | 0.7220 | +0.0090 |
| MUTAG | `global_cluster_k4` | `h128_64_d05_lr5e4_wd1e2` | `ca_random_graph`, h=3/1, mask=[0,2,3] | 1046 | **0.8508 +/- 0.0553** | 0.8349 | +0.0159 |
| PTC_MR | `sum_global_cluster_k8` | `h256_128_d03_lr1e3_wd1e4` | `ca_random_graph`, h=6/3, mask=[1,2,6,16] | 2334 | **0.6343 +/- 0.0555** | 0.6082 | +0.0261 |

Direct summing was not the best recipe on any dataset. The improvement over
`sum_norm` ranges from +0.0090 to +0.0350, which supports the concern that
blindly adding all color tokens can erase useful distributional information.

## Baseline Comparison

Parenthesized values are MLP minus baseline.

| Dataset | MLP | Direct Sum | Context WL-SVM | Best Context-GNN/NegAug | Best Non-Context | Previous WLCL | Classic GNN Best |
|---|---:|---:|---:|---:|---:|---:|---:|
| BZR | 0.8568 +/- 0.0262 (`moments`) | 0.8321 (+0.0247) | 0.9012 (-0.0444) | 0.8642 (-0.0074) | DGK+SVM 0.8495 (+0.0073) | 0.8420 (+0.0148) | GIN 0.8222 (+0.0347) |
| COX2 | 0.7752 +/- 0.0177 (`moments`) | 0.7517 (+0.0235) | 0.8501 (-0.0749) | 0.8160 (-0.0408) | GIN+soft WLCL 0.8009 (-0.0257) | 0.8009 (-0.0257) | GCN 0.7924 (-0.0172) |
| DHFR | 0.8096 +/- 0.0266 (`sum_global_cluster_k8`) | 0.7989 (+0.0106) | 0.8598 (-0.0502) | 0.7963 (+0.0133) | DGK+SVM 0.8148 (-0.0052) | 0.6931 (+0.1165) | DGCNN 0.6335 (+0.1760) |
| ENZYMES | 0.4717 +/- 0.0314 (`global_cluster_k4`) | 0.4367 (+0.0350) | 0.5983 (-0.1266) | 0.4267 (+0.0450) | GIN+soft WLCL 0.3267 (+0.1450) | 0.3267 (+0.1450) | DGCNN 0.3183 (+0.1533) |
| IMDB-BINARY | 0.7310 +/- 0.0180 (`sum_global_cluster_k4`) | 0.7220 (+0.0090) | 0.7470 (-0.0160) | 0.7530 (-0.0220) | GIN+soft WLCL 0.7510 (-0.0200) | 0.7510 (-0.0200) | GIN 0.7410 (-0.0100) |
| MUTAG | 0.8508 +/- 0.0553 (`global_cluster_k4`) | 0.8349 (+0.0159) | 0.9094 (-0.0586) | 0.8718 (-0.0210) | GraphCL 0.8936 (-0.0428) | 0.8664 (-0.0156) | DGCNN 0.8505 (+0.0003) |
| PTC_MR | 0.6343 +/- 0.0555 (`sum_global_cluster_k8`) | 0.6082 (+0.0261) | 0.7064 (-0.0721) | 0.6425 (-0.0082) | SimGRACE 0.6248 (+0.0095) | 0.6076 (+0.0267) | PNA 0.5987 (+0.0355) |

Summary:

- The MLP graph-embedding variant improves over direct-sum pooling on all 7
  datasets.
- It beats the best local classic GNN on 5 of 7 datasets, with MUTAG
  effectively tied.
- It beats previous non-context WLCL on BZR, DHFR, ENZYMES, and PTC_MR, but
  trails on MUTAG, COX2, and IMDB-BINARY.
- It does not match the context-aware WL-SVM on any dataset. The SVM kernel
  remains the strongest context-aware variant in these runs.
- It beats the selected context-aware GNN/negative-augmentation baseline on
  DHFR and ENZYMES, but trails it on the other 5 datasets.

## Cluster Notes

- Cluster/subgraph recipes won on 5 of 7 datasets: MUTAG, PTC_MR, ENZYMES,
  IMDB-BINARY, and DHFR.
- `moments` won on BZR and COX2, suggesting that preserving spread/range can be
  enough even without explicit cluster slots.
- `local_top3` did not win. Keep it only as a reference: local clusters are not
  globally aligned across graphs.
- For winning cluster recipes, graph-level active cluster counts were usually
  high and cluster entropy was nontrivial. The sampled cosine silhouette was
  often modest, so these are not perfectly separated clusters, but preserving
  subgraph-wise components still helped MLP performance.

## Artifacts

- Combined rows:
  `context_aware_wl/runs/context_mlp_combined_top1_top2_20260809/context_aware_mlp_rows.csv`
- Combined summary:
  `context_aware_wl/runs/context_mlp_combined_top1_top2_20260809/context_aware_mlp_summary.csv`
- Baseline comparison:
  `context_aware_wl/runs/context_mlp_combined_top1_top2_20260809/context_aware_mlp_baseline_comparison.csv`
- Per-recipe summary:
  `context_aware_wl/runs/context_mlp_combined_top1_top2_20260809/context_aware_mlp_recipe_summary.csv`
- Baseline comparison report:
  `context_aware_wl/runs/context_mlp_combined_top1_top2_20260809/BASELINE_COMPARISON.md`
- Full top-2 report:
  `context_aware_wl/runs/context_mlp_top2_default_20260809/CONTEXT_AWARE_MLP_SEARCH.md`

## Caution

These are single-seed 5-fold CV search results. The best recipe/code is ready
to use as the current no-GNN MLP version, but any non-best recipe in the script
is retained only for follow-up reference and should be used cautiously.
