# Completed Context-Aware WL-SVM Comparison

Last updated: 2026-07-25 UTC.

This table uses the best context-aware WL-SVM result from finished runs only.
All seven datasets now have at least one finished context-aware WL-SVM result.
The original extra-random `DHFR` run is still running, so the `DHFR` row may
improve again when that final sweep completes.

## Best Completed Results

| Dataset | Context-aware WL-SVM best | Best non-context baseline in repo | Delta vs best baseline | Best external / structural baseline | Previous WLCL best | Context-aware source |
|---|---:|---:|---:|---:|---:|---|
| MUTAG | **0.9094 +/- 0.0223** | GraphCL 0.8936 | **+0.0158** | GraphCL 0.8936 | DGCNN+soft WLCL 0.8664 +/- 0.0768 | `mutag_graphcl_hunt_mask023_stage2` |
| PTC_MR | **0.7064 +/- 0.0344** | SimGRACE 0.6248 | **+0.0816** | SimGRACE 0.6248 | GIN+hard WLCL 0.6076 +/- 0.0369 | `other_datasets_context_svm_random_extra_20260725_164724_ptc_mr` |
| ENZYMES | **0.5983 +/- 0.0266** | GIN+soft WLCL 0.3267 +/- 0.0335 | **+0.2716** | DGK+SVM 0.3200 +/- 0.0323 | GIN+soft WLCL 0.3267 +/- 0.0335 | `other_datasets_context_svm_random_extra_20260725_164724_enzymes` |
| IMDB-BINARY | 0.7470 +/- 0.0075 | GIN+soft WLCL 0.7510 +/- 0.0275 | -0.0040 | GSN-style 0.7310 +/- 0.0206 | GIN+soft WLCL 0.7510 +/- 0.0275 | `other_datasets_context_svm_20260725_164619_imdb_binary` |
| BZR | **0.9012 +/- 0.0078** | DGK+SVM 0.8495 +/- 0.0257 | **+0.0517** | DGK+SVM 0.8495 +/- 0.0257 | GIN+hard WLCL 0.8420 +/- 0.0207 | `other_datasets_context_svm_20260725_164619_bzr` |
| COX2 | **0.8501 +/- 0.0150** | GIN+soft WLCL 0.8009 +/- 0.0192 | **+0.0492** | NGNN 0.7920 +/- 0.0500 | GIN+soft WLCL 0.8009 +/- 0.0192 | `other_datasets_context_svm_20260725_164619_cox2` |
| DHFR | **0.8598 +/- 0.0283** | DGK+SVM 0.8148 +/- 0.0321 | **+0.0450** | DGK+SVM 0.8148 +/- 0.0321 | GIN+soft WLCL 0.6931 +/- 0.0434 | `residual_shards_20260725_192120_dhfr_shard06_12_13_16_28_41_47_52__0_2_13_15_23_33_50_51` |

## Context-Aware Hyperparameters

| Dataset | Variant | h1 | h2 | Mask | w1 | Context blend | Gamma | C |
|---|---|---:|---:|---|---:|---:|---:|---:|
| MUTAG | `ca_random_graph` | 3 | 1 | `[0, 2, 3]` | 0.00 | 0.50 | 2.00 | 10 |
| PTC_MR | `ca_random_graph` | 6 | 3 | `[1, 2, 6, 16]` | 0.50 | 0.50 | 0.50 | 10 |
| ENZYMES | `ca_cooccur_graph` | 3 | 1 | `[]` | 0.00 | 0.50 | 2.00 | 100 |
| IMDB-BINARY | `ca_cooccur_graph` | 2 | 1 | `[]` | 1.00 | 0.50 | 2.00 | 1 |
| BZR | `ca_random_graph` | 4 | 3 | `[]` | 0.25 | 0.25 | 2.00 | 10 |
| COX2 | `ca_cooccur_graph` | 3 | 1 | `[]` | 1.00 | 0.25 | 1.00 | 100 |
| DHFR | `ca_cooccur_graph` | 7 | 1 | `[12, 13, 16, 28, 41, 47, 52]` | 0.25 | 0.50 | 0.50 | 100 |

## Source Files

- Context-aware MUTAG hunt: `context_aware_wl/runs/mutag_graphcl_hunt_mask023_stage2/hunt_rows.csv`
- Context-aware other datasets:
  - `context_aware_wl/runs/other_datasets_context_svm_20260725_164619_*/hunt_rows.csv`
  - `context_aware_wl/runs/other_datasets_context_svm_random_extra_20260725_164724_*/hunt_rows.csv`
  - `context_aware_wl/runs/residual_shards_20260725_192120_*/hunt_rows.csv`
- Previous WLCL best: `results/gin_gine_wl/BEST_OUR_MODEL_HYPERPARAMETERS.md`
- External / structural comparison: `results/benchmarks/REQUESTED_MODELS_COMPLETED_INTERIM.md`
- Classic GNN comparison: `results/benchmarks/classic_gnn_models_7datasets_5fold_50ep/BENCHMARK_COMPARISON.md`

Notes:

- "Best non-context baseline in repo" is the best value among the external /
  structural baselines, classic GNN baselines, and previous non-context WLCL
  results available locally.
- External SSL rows such as GraphCL, HTML, and SimGRACE do not include a parsed
  per-fold standard deviation in the local benchmark summary.
- The original extra-random `DHFR` sweep is still running. The table will be
  updated if it improves over the completed residual-shard result.
