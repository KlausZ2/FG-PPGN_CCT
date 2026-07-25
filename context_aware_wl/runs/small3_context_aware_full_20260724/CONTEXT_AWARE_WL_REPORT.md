# Context-Aware WL Small3 Report

This run is isolated under `context_aware_wl/` and does not overwrite the original WLCL scripts.

## Configuration

- Datasets: MUTAG, PTC_MR, BZR
- Kernel variants: ca_random_graph, ca_cooccur_graph, ca_tfidf_cooccur, ca_cooccur_blend
- Epochs/folds: 50/5
- Seed: 20260712
- Context dim/alpha: 128/1.0
- Soft base epochs/samples/negatives/init: 5/64/5/normal

## Variant Ideas

- `ca_random_graph`: Context-aware graph-color embeddings with random base color vectors.
- `ca_cooccur_graph`: Context-aware graph-color embeddings using the old co-occurrence-trained base vectors.
- `ca_tfidf_cooccur`: Co-occurrence base plus stronger graph context and TF-IDF-style color weighting.
- `ca_cooccur_blend`: Context-aware kernel blended with the original co-occurrence soft matching kernel.

## Best By Dataset

| Dataset | Runs | Best Kernel | Model | h1 | h2 | Mask | Test Acc |
|---|---:|---|---|---:|---:|---|---:|
| BZR | 4 | ca_cooccur_graph | gin | 6 | 5 | `[7, 10, 32, 50]` | 0.8469 +/- 0.0168 |
| MUTAG | 4 | ca_random_graph | dgcnn | 2 | 4 | `[0, 2, 3]` | 0.8613 +/- 0.0670 |
| PTC_MR | 4 | ca_tfidf_cooccur | gin | 1 | 1 | `[1, 2, 4, 5, 6, 10, 11, 12, 14]` | 0.5929 +/- 0.0209 |

## All Runs

| Dataset | Kernel | Model | h1 | h2 | Mask | Test Acc | Val Acc | Seconds | WL Cache |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| BZR | ca_cooccur_blend | gin | 6 | 5 | `[7, 10, 32, 50]` | 0.8345 +/- 0.0105 | 0.8543 +/- 0.0103 | 11.7 | `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/small3_context_aware_full_20260724/bzr/ca_cooccur_blend/wl_context.npz` |
| BZR | ca_cooccur_graph | gin | 6 | 5 | `[7, 10, 32, 50]` | 0.8469 +/- 0.0168 | 0.8641 +/- 0.0279 | 12.3 | `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/small3_context_aware_full_20260724/bzr/ca_cooccur_graph/wl_context.npz` |
| BZR | ca_random_graph | gin | 6 | 5 | `[7, 10, 32, 50]` | 0.8395 +/- 0.0157 | 0.8592 +/- 0.0173 | 15.8 | `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/small3_context_aware_full_20260724/bzr/ca_random_graph/wl_context.npz` |
| BZR | ca_tfidf_cooccur | gin | 6 | 5 | `[7, 10, 32, 50]` | 0.8346 +/- 0.0145 | 0.8592 +/- 0.0201 | 11.6 | `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/small3_context_aware_full_20260724/bzr/ca_tfidf_cooccur/wl_context.npz` |
| MUTAG | ca_cooccur_blend | dgcnn | 2 | 4 | `[0, 2, 3]` | 0.8505 +/- 0.0612 | 0.8558 +/- 0.0818 | 7.3 | `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/small3_context_aware_full_20260724/mutag/ca_cooccur_blend/wl_context.npz` |
| MUTAG | ca_cooccur_graph | dgcnn | 2 | 4 | `[0, 2, 3]` | 0.8560 +/- 0.0652 | 0.8558 +/- 0.0818 | 7.2 | `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/small3_context_aware_full_20260724/mutag/ca_cooccur_graph/wl_context.npz` |
| MUTAG | ca_random_graph | dgcnn | 2 | 4 | `[0, 2, 3]` | 0.8613 +/- 0.0670 | 0.8558 +/- 0.0818 | 10.3 | `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/small3_context_aware_full_20260724/mutag/ca_random_graph/wl_context.npz` |
| MUTAG | ca_tfidf_cooccur | dgcnn | 2 | 4 | `[0, 2, 3]` | 0.8558 +/- 0.0662 | 0.8610 +/- 0.0833 | 7.4 | `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/small3_context_aware_full_20260724/mutag/ca_tfidf_cooccur/wl_context.npz` |
| PTC_MR | ca_cooccur_blend | gin | 1 | 1 | `[1, 2, 4, 5, 6, 10, 11, 12, 14]` | 0.5902 +/- 0.0147 | 0.6105 +/- 0.0201 | 11.2 | `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/small3_context_aware_full_20260724/ptc_mr/ca_cooccur_blend/wl_context.npz` |
| PTC_MR | ca_cooccur_graph | gin | 1 | 1 | `[1, 2, 4, 5, 6, 10, 11, 12, 14]` | 0.5786 +/- 0.0382 | 0.6134 +/- 0.0142 | 11.5 | `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/small3_context_aware_full_20260724/ptc_mr/ca_cooccur_graph/wl_context.npz` |
| PTC_MR | ca_random_graph | gin | 1 | 1 | `[1, 2, 4, 5, 6, 10, 11, 12, 14]` | 0.5842 +/- 0.0100 | 0.6046 +/- 0.0169 | 11.8 | `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/small3_context_aware_full_20260724/ptc_mr/ca_random_graph/wl_context.npz` |
| PTC_MR | ca_tfidf_cooccur | gin | 1 | 1 | `[1, 2, 4, 5, 6, 10, 11, 12, 14]` | 0.5929 +/- 0.0209 | 0.6047 +/- 0.0218 | 11.1 | `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/small3_context_aware_full_20260724/ptc_mr/ca_tfidf_cooccur/wl_context.npz` |

## Output Files

- Results CSV: `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/small3_context_aware_full_20260724/context_aware_results.csv`
- Summary CSV: `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/small3_context_aware_full_20260724/context_aware_summary.csv`
- Results JSON: `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/small3_context_aware_full_20260724/context_aware_results.json`
- This report: `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/small3_context_aware_full_20260724/CONTEXT_AWARE_WL_REPORT.md`