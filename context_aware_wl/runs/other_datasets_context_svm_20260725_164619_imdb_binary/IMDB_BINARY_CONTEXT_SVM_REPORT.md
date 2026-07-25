# IMDB-BINARY Context-Aware WL-SVM Search

- Target: not configured
- Folds: 5
- Seed: 20260712
- Status: COMPLETED
- Best context-aware: 0.7470 +/- 0.0075 (ca_cooccur_graph, h=(2,1), mask=[])

## Top Context-Aware Rows

| Rank | Stage | Variant | h1 | h2 | Mask | w1 | Context Blend | Gamma | C | Test Acc | Fold Scores |
|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| 1 | context_guided | ca_cooccur_graph | 2 | 1 | `[]` | 1.00 | 0.50 | 2.00 | 1 | 0.7470 +/- 0.0075 | `[0.745, 0.74, 0.74, 0.75, 0.76]` |
| 2 | context_guided | ca_cooccur_graph | 2 | 2 | `[]` | 1.00 | 0.50 | 2.00 | 1 | 0.7470 +/- 0.0075 | `[0.745, 0.74, 0.74, 0.75, 0.76]` |
| 3 | context_guided | ca_random_graph | 1 | 1 | `[]` | 1.00 | 0.00 | 2.00 | 10 | 0.7440 +/- 0.0146 | `[0.72, 0.74, 0.75, 0.745, 0.765]` |
| 4 | context_guided | ca_random_graph | 1 | 2 | `[]` | 1.00 | 0.00 | 2.00 | 10 | 0.7440 +/- 0.0146 | `[0.72, 0.74, 0.75, 0.745, 0.765]` |
| 5 | context_guided | ca_cooccur_graph | 1 | 1 | `[]` | 1.00 | 0.50 | 2.00 | 10 | 0.7400 +/- 0.0118 | `[0.72, 0.735, 0.745, 0.745, 0.755]` |
| 6 | context_guided | ca_cooccur_graph | 1 | 2 | `[]` | 1.00 | 0.50 | 2.00 | 10 | 0.7400 +/- 0.0118 | `[0.72, 0.735, 0.745, 0.745, 0.755]` |
| 7 | context_guided | ca_random_graph | 1 | 1 | `[]` | 1.00 | 0.50 | 2.00 | 10 | 0.7390 +/- 0.0136 | `[0.72, 0.73, 0.745, 0.74, 0.76]` |
| 8 | context_guided | ca_random_graph | 1 | 2 | `[]` | 1.00 | 0.50 | 2.00 | 10 | 0.7390 +/- 0.0136 | `[0.72, 0.73, 0.745, 0.74, 0.76]` |
| 9 | context_guided | ca_random_graph | 4 | 2 | `[]` | 0.00 | 0.50 | 1.00 | 1 | 0.7380 +/- 0.0117 | `[0.72, 0.735, 0.755, 0.735, 0.745]` |
| 10 | context_guided | ca_random_graph | 4 | 1 | `[]` | 0.50 | 0.50 | 2.00 | 1 | 0.7350 +/- 0.0077 | `[0.73, 0.735, 0.73, 0.73, 0.75]` |
| 11 | context_guided | ca_random_graph | 1 | 1 | `[]` | 1.00 | 0.00 | 1.00 | 10 | 0.7350 +/- 0.0089 | `[0.73, 0.74, 0.745, 0.72, 0.74]` |
| 12 | context_guided | ca_random_graph | 1 | 2 | `[]` | 1.00 | 0.00 | 1.00 | 10 | 0.7350 +/- 0.0089 | `[0.73, 0.74, 0.745, 0.72, 0.74]` |
| 13 | context_guided | ca_random_graph | 4 | 1 | `[]` | 1.00 | 0.50 | 2.00 | 1 | 0.7350 +/- 0.0158 | `[0.71, 0.74, 0.745, 0.725, 0.755]` |
| 14 | context_guided | ca_cooccur_graph | 2 | 1 | `[]` | 0.50 | 0.50 | 2.00 | 1 | 0.7340 +/- 0.0073 | `[0.725, 0.74, 0.73, 0.745, 0.73]` |
| 15 | context_guided | ca_cooccur_graph | 4 | 1 | `[]` | 0.50 | 0.50 | 0.50 | 1 | 0.7330 +/- 0.0068 | `[0.74, 0.74, 0.735, 0.725, 0.725]` |
| 16 | context_guided | ca_cooccur_graph | 2 | 1 | `[]` | 1.00 | 0.50 | 1.00 | 1 | 0.7330 +/- 0.0075 | `[0.73, 0.74, 0.74, 0.735, 0.72]` |
| 17 | context_guided | ca_cooccur_graph | 2 | 2 | `[]` | 1.00 | 0.50 | 1.00 | 1 | 0.7330 +/- 0.0075 | `[0.73, 0.74, 0.74, 0.735, 0.72]` |
| 18 | context_guided | ca_cooccur_graph | 4 | 2 | `[]` | 0.00 | 0.50 | 1.00 | 1 | 0.7330 +/- 0.0121 | `[0.715, 0.74, 0.75, 0.735, 0.725]` |
| 19 | context_guided | ca_random_graph | 4 | 2 | `[]` | 0.50 | 0.50 | 2.00 | 1 | 0.7330 +/- 0.0140 | `[0.71, 0.745, 0.73, 0.73, 0.75]` |
| 20 | context_guided | ca_random_graph | 4 | 1 | `[]` | 0.50 | 0.00 | 1.00 | 1 | 0.7330 +/- 0.0169 | `[0.7, 0.735, 0.745, 0.745, 0.74]` |
| 21 | context_guided | ca_random_graph | 4 | 1 | `[]` | 0.50 | 0.00 | 1.00 | 1 | 0.7330 +/- 0.0169 | `[0.7, 0.735, 0.745, 0.745, 0.74]` |
| 22 | context_guided | ca_random_graph | 4 | 1 | `[]` | 1.00 | 0.50 | 2.00 | 1 | 0.7330 +/- 0.0183 | `[0.715, 0.735, 0.715, 0.735, 0.765]` |
| 23 | context_guided | ca_random_graph | 4 | 2 | `[]` | 1.00 | 0.50 | 2.00 | 1 | 0.7330 +/- 0.0183 | `[0.715, 0.735, 0.715, 0.735, 0.765]` |
| 24 | context_guided | ca_cooccur_graph | 4 | 2 | `[]` | 0.50 | 0.50 | 1.00 | 10 | 0.7330 +/- 0.0103 | `[0.745, 0.745, 0.73, 0.72, 0.725]` |
| 25 | context_guided | ca_random_graph | 4 | 1 | `[]` | 1.00 | 0.50 | 1.00 | 1 | 0.7330 +/- 0.0117 | `[0.72, 0.75, 0.74, 0.72, 0.735]` |
| 26 | context_guided | ca_random_graph | 4 | 2 | `[]` | 0.00 | 0.50 | 2.00 | 1 | 0.7330 +/- 0.0150 | `[0.705, 0.735, 0.74, 0.735, 0.75]` |
| 27 | context_guided | ca_random_graph | 1 | 2 | `[]` | 0.00 | 0.50 | 1.00 | 1 | 0.7330 +/- 0.0181 | `[0.75, 0.71, 0.755, 0.735, 0.715]` |
| 28 | context_guided | ca_cooccur_graph | 2 | 2 | `[]` | 0.50 | 0.00 | 2.00 | 1 | 0.7320 +/- 0.0081 | `[0.735, 0.725, 0.74, 0.74, 0.72]` |
| 29 | context_guided | ca_cooccur_graph | 4 | 2 | `[]` | 0.50 | 0.50 | 0.50 | 1 | 0.7320 +/- 0.0081 | `[0.735, 0.745, 0.73, 0.72, 0.73]` |
| 30 | context_guided | ca_cooccur_graph | 4 | 1 | `[]` | 1.00 | 0.50 | 2.00 | 0.1 | 0.7320 +/- 0.0112 | `[0.74, 0.735, 0.735, 0.71, 0.74]` |
| 31 | context_guided | ca_cooccur_graph | 4 | 2 | `[]` | 1.00 | 0.50 | 2.00 | 0.1 | 0.7320 +/- 0.0112 | `[0.74, 0.735, 0.735, 0.71, 0.74]` |
| 32 | context_guided | ca_cooccur_graph | 2 | 1 | `[]` | 1.00 | 0.00 | 2.00 | 1 | 0.7320 +/- 0.0140 | `[0.755, 0.735, 0.715, 0.72, 0.735]` |
| 33 | context_guided | ca_cooccur_graph | 2 | 2 | `[]` | 1.00 | 0.00 | 2.00 | 1 | 0.7320 +/- 0.0140 | `[0.755, 0.735, 0.715, 0.72, 0.735]` |
| 34 | context_guided | ca_random_graph | 4 | 1 | `[]` | 0.50 | 0.00 | 2.00 | 1 | 0.7320 +/- 0.0140 | `[0.705, 0.735, 0.74, 0.745, 0.735]` |
| 35 | context_guided | ca_random_graph | 4 | 1 | `[]` | 0.50 | 0.00 | 2.00 | 1 | 0.7320 +/- 0.0140 | `[0.705, 0.735, 0.74, 0.745, 0.735]` |
| 36 | context_guided | ca_cooccur_graph | 4 | 1 | `[]` | 0.50 | 0.50 | 2.00 | 1 | 0.7320 +/- 0.0169 | `[0.735, 0.735, 0.72, 0.71, 0.76]` |
| 37 | context_guided | ca_cooccur_graph | 2 | 1 | `[]` | 1.00 | 0.00 | 1.00 | 10 | 0.7320 +/- 0.0220 | `[0.745, 0.73, 0.69, 0.75, 0.745]` |
| 38 | context_guided | ca_cooccur_graph | 2 | 2 | `[]` | 1.00 | 0.00 | 1.00 | 10 | 0.7320 +/- 0.0220 | `[0.745, 0.73, 0.69, 0.75, 0.745]` |
| 39 | context_guided | ca_random_graph | 4 | 1 | `[]` | 0.50 | 0.50 | 2.00 | 1 | 0.7320 +/- 0.0157 | `[0.71, 0.735, 0.74, 0.72, 0.755]` |
| 40 | context_guided | ca_random_graph | 2 | 2 | `[]` | 0.00 | 0.50 | 1.00 | 1 | 0.7310 +/- 0.0058 | `[0.725, 0.735, 0.74, 0.73, 0.725]` |

## Output Files

- Rows CSV: `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/other_datasets_context_svm_20260725_164619_imdb_binary/hunt_rows.csv`
- Rows JSON: `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/other_datasets_context_svm_20260725_164619_imdb_binary/hunt_rows.json`
- This report: `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/other_datasets_context_svm_20260725_164619_imdb_binary/IMDB_BINARY_CONTEXT_SVM_REPORT.md`