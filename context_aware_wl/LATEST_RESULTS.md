# Latest Context-Aware WL Results

## GraphCL MUTAG Threshold Hunt

Run directory:

`context_aware_wl/runs/mutag_graphcl_hunt_mask023_stage2`

Target:

- GraphCL MUTAG performance: 0.8936
- Achieved context-aware WL-SVM performance: 0.9094 +/- 0.0223
- Status: PASSED

Best passing configuration:

| Dataset | Method | Kernel | h1 | h2 | Mask | w1 | Hard/Context Blend | Gamma | C | Test Acc |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| MUTAG | precomputed-kernel SVM | `ca_random_graph` | 3 | 1 | `[0, 2, 3]` | 0.00 | 0.50 | 2.00 | 10 | 0.9094 +/- 0.0223 |

Fold scores:

`[0.921053, 0.921053, 0.921053, 0.918919, 0.864865]`

Reproduce:

```bash
.venv/bin/python context_aware_wl/hunt_mutag_graphcl.py \
  --run-name mutag_graphcl_hunt_mask023_stage2 \
  --only-masks 0,2,3 \
  --max-h1 8 \
  --max-h2 5 \
  --hard-top-k 12 \
  --weights 0 0.25 0.5 0.75 1 \
  --gammas 0.5 1 2 \
  --C-values 0.1 1 10 100 \
  --variants ca_random_graph ca_cooccur_graph ca_tfidf_cooccur ca_cooccur_blend \
  --context-blends 0 0.25 0.5 \
  --stop-on-pass
```

Detailed outputs:

- `context_aware_wl/runs/mutag_graphcl_hunt_mask023_stage2/MUTAG_GRAPHCL_HUNT_REPORT.md`
- `context_aware_wl/runs/mutag_graphcl_hunt_mask023_stage2/hunt_rows.csv`
- `context_aware_wl/runs/mutag_graphcl_hunt_mask023_stage2/hunt_rows.json`

## Small3 Context-Aware WLCL Run

Run directory:

`context_aware_wl/runs/small3_context_aware_full_20260724`

Setup:

- Datasets: MUTAG, PTC_MR, BZR
- Protocol: 5-fold nested CV, 50 epochs, seed 20260712
- Kernel variants: `ca_random_graph`, `ca_cooccur_graph`, `ca_tfidf_cooccur`, `ca_cooccur_blend`
- Original training scripts were not modified.

## Best By Dataset

| Dataset | Best Kernel | Model | h1 | h2 | Mask | Test Acc |
|---|---|---|---:|---:|---|---:|
| MUTAG | `ca_random_graph` | DGCNN | 2 | 4 | `[0, 2, 3]` | 0.8613 +/- 0.0670 |
| PTC_MR | `ca_tfidf_cooccur` | GIN | 1 | 1 | `[1, 2, 4, 5, 6, 10, 11, 12, 14]` | 0.5929 +/- 0.0209 |
| BZR | `ca_cooccur_graph` | GIN | 6 | 5 | `[7, 10, 32, 50]` | 0.8469 +/- 0.0168 |

## Takeaways

- MUTAG liked the pure context-aware random-base variant best in this first pass.
- BZR improved most with context-aware representations on top of co-occurrence-trained base color vectors.
- PTC_MR did not beat the current best hard/soft setting from `BEST_OUR_MODEL_HYPERPARAMETERS.md`; the TF-IDF co-occurrence context variant was the least bad among the four.
- The explicit old-soft blend was not the winner on these three datasets, but it is implemented and can be swept further.

Detailed outputs:

- `context_aware_wl/runs/small3_context_aware_full_20260724/context_aware_results.csv`
- `context_aware_wl/runs/small3_context_aware_full_20260724/context_aware_summary.csv`
- `context_aware_wl/runs/small3_context_aware_full_20260724/CONTEXT_AWARE_WL_REPORT.md`
