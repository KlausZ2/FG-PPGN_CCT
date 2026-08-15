# Clustered Context-Aware GNN Results

Date: 2026-08-10 UTC.

## Main Result

The table is shown before interpretation. `Direct rerun` is the controlled no-clustering reference from the same code and environment. `Historical selected` is the repository-selected CA-GNN/negative-augmentation result available before this change.

| Dataset | Backbone | Best clustered scheme | Clustered CA-GNN | Direct rerun | Delta vs direct | Historical selected | Delta vs historical | Best overall |
|---|---|---|---|---|---|---|---|---|
| BZR | GINE | `k4_chamfer_d25` | **0.8666 +/- 0.0186** | 0.8370 +/- 0.0145 | +0.0296 | 0.8642 +/- 0.0351 | +0.0024 | CA-SVM (fair) (0.8814) |
| COX2 | GCN | `k8_rbf05_d25` | **0.8247 +/- 0.0486** | 0.8053 +/- 0.0408 | +0.0194 | 0.8160 +/- 0.0352 | +0.0087 | Clustered CA-GNN (0.8247) |
| DHFR | GIN | `k8_rbf05_d25` | **0.7936 +/- 0.0187** | 0.7870 +/- 0.0253 | +0.0066 | 0.7963 +/- 0.0285 | -0.0027 | CA-SVM (fair) (0.8214) |
| ENZYMES | DGCNN | `k4_chamfer_d25` | **0.4183 +/- 0.0420** | 0.3950 +/- 0.0267 | +0.0233 | 0.4267 +/- 0.0546 | -0.0084 | CA-SVM (fair) (0.5367) |
| IMDB-BINARY | GCN | `k8_rbf05_d25` | **0.7470 +/- 0.0354** | 0.7300 +/- 0.0235 | +0.0170 | 0.7530 +/- 0.0424 | -0.0060 | CA-GNN/NegAug (0.7530) |
| MUTAG | DGCNN | `k8_rbf05_d25` | **0.8556 +/- 0.0762** | 0.8558 +/- 0.0636 | -0.0001 | 0.8718 +/- 0.0673 | -0.0162 | GraphCL (0.8936) |
| PTC_MR | DGCNN | `k4_chamfer_d25` | **0.6368 +/- 0.0613** | 0.6048 +/- 0.0391 | +0.0320 | 0.6425 +/- 0.0568 | -0.0057 | CA-GNN/NegAug (0.6425) |

Controlled comparison: clustering improves 6/7 datasets, with mean delta +0.0183 and median delta +0.0194.
Historical comparison: it improves 2/7 repository-selected scores, with mean delta -0.0040.

## All Baseline Models

All baseline families from `all_model_performance_wide.csv` are retained below. Protocols are not perfectly identical; in particular, the new clustered result is search-best after a screening phase.

| Dataset | Clustered CA-GNN | CA-SVM (fair) | CA-GNN/NegAug | CA-MLP | CA-MLP direct-sum | WLCL best | GraphCL | HTML | SimGRACE | NGNN | PPGN-style | GSN-style | DGK+SVM | GCN | GraphSAGE | GAT | GIN | PNA | DGCNN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BZR | 0.8666 +/- 0.0186 | 0.8814 +/- 0.0203 | 0.8642 +/- 0.0351 | 0.8568 +/- 0.0262 | 0.8321 | 0.8420 +/- 0.0207 | 0.8346 | 0.8026 | 0.8001 | 0.7980 +/- 0.0710 | 0.8024 +/- 0.0122 | 0.7802 +/- 0.0217 | 0.8495 +/- 0.0257 | 0.8097 +/- 0.0292 | 0.7852 +/- 0.0178 | 0.7877 +/- 0.0037 | 0.8222 +/- 0.0233 | 0.8024 +/- 0.0244 | 0.8026 +/- 0.0293 |
| COX2 | 0.8247 +/- 0.0486 | 0.8137 +/- 0.0184 | 0.8160 +/- 0.0352 | 0.7752 +/- 0.0177 | 0.7517 | 0.8009 +/- 0.0192 | 0.7816 | 0.7816 | 0.7858 | 0.7920 +/- 0.0500 | 0.7816 +/- 0.0041 | 0.7859 +/- 0.0109 | 0.7837 +/- 0.0108 | 0.7924 +/- 0.0188 | 0.7816 +/- 0.0079 | 0.7816 +/- 0.0041 | 0.7795 +/- 0.0306 | 0.7880 +/- 0.0040 | 0.7795 +/- 0.0075 |
| DHFR | 0.7936 +/- 0.0187 | 0.8214 +/- 0.0231 | 0.7963 +/- 0.0285 | 0.8096 +/- 0.0266 | 0.7989 | 0.6931 +/- 0.0434 | 0.6706 | 0.6495 | 0.762 | 0.6560 +/- 0.0600 | 0.6018 +/- 0.0162 | 0.7408 +/- 0.0268 | 0.8148 +/- 0.0321 | 0.6058 +/- 0.0189 | 0.5965 +/- 0.0470 | 0.6032 +/- 0.0135 | 0.6164 +/- 0.0076 | 0.6005 +/- 0.0188 | 0.6335 +/- 0.0681 |
| ENZYMES | 0.4183 +/- 0.0420 | 0.5367 +/- 0.0352 | 0.4267 +/- 0.0546 | 0.4717 +/- 0.0314 | 0.4367 | 0.3267 +/- 0.0335 | 0.2917 | 0.315 | 0.2783 | 0.3150 +/- 0.0760 | 0.1683 +/- 0.0193 | 0.2967 +/- 0.0504 | 0.3200 +/- 0.0323 | 0.2583 +/- 0.0558 | 0.2433 +/- 0.0153 | 0.2233 +/- 0.0382 | 0.2867 +/- 0.0407 | 0.2033 +/- 0.0296 | 0.3183 +/- 0.0509 |
| IMDB-BINARY | 0.7470 +/- 0.0354 | 0.7180 +/- 0.0314 | 0.7530 +/- 0.0424 | 0.7310 +/- 0.0180 | 0.722 | 0.7510 +/- 0.0275 | 0.714 | 0.718 | 0.715 | 0.7200 +/- 0.0410 | 0.6990 +/- 0.0357 | 0.7310 +/- 0.0206 | 0.6640 +/- 0.0231 | 0.7390 +/- 0.0328 | 0.7170 +/- 0.0277 | 0.7200 +/- 0.0274 | 0.7410 +/- 0.0287 | 0.6350 +/- 0.0444 | 0.7240 +/- 0.0150 |
| MUTAG | 0.8556 +/- 0.0762 | 0.8407 +/- 0.0572 | 0.8718 +/- 0.0673 | 0.8508 +/- 0.0553 | 0.8349 | 0.8664 +/- 0.0768 | 0.8936 | 0.8719 | 0.8664 | 0.8680 +/- 0.0670 | 0.7605 +/- 0.0511 | 0.8290 +/- 0.0972 | 0.7872 +/- 0.0836 | 0.6755 +/- 0.0196 | 0.6811 +/- 0.0264 | 0.6650 +/- 0.0087 | 0.7659 +/- 0.0520 | 0.7603 +/- 0.0764 | 0.8505 +/- 0.0513 |
| PTC_MR | 0.6368 +/- 0.0613 | 0.5900 +/- 0.0475 | 0.6425 +/- 0.0568 | 0.6343 +/- 0.0555 | 0.6082 | 0.6076 +/- 0.0369 | 0.6106 | 0.567 | 0.6248 | 0.5820 +/- 0.0790 | 0.5490 +/- 0.0891 | 0.5559 +/- 0.0654 | 0.5788 +/- 0.0277 | 0.5664 +/- 0.0548 | 0.5635 +/- 0.0480 | 0.5613 +/- 0.0451 | 0.5813 +/- 0.0217 | 0.5987 +/- 0.0399 | 0.5813 +/- 0.0667 |

## Cluster Heterogeneity

| Dataset | Best scheme | k | Mean silhouette | Explained dispersion | Active clusters | Mass entropy | Orders passing rule |
|---|---|---|---|---|---|---|---|
| BZR | `k4_chamfer_d25` | 4 | 0.0437 | 0.1355 | 4.00 | 0.8266 | 0/2 |
| COX2 | `k8_rbf05_d25` | 8 | 0.0870 | 0.2696 | 7.68 | 0.8524 | 2/2 |
| DHFR | `k8_rbf05_d25` | 8 | 0.0762 | 0.2034 | 7.99 | 0.8967 | 1/2 |
| ENZYMES | `k4_chamfer_d25` | 4 | 0.1064 | 0.2499 | 3.84 | 0.7892 | 2/2 |
| IMDB-BINARY | `k8_rbf05_d25` | 8 | 0.1729 | 0.3608 | 4.39 | 0.5327 | 2/2 |
| MUTAG | `k8_rbf05_d25` | 8 | 0.1817 | 0.3914 | 7.72 | 0.7427 | 2/2 |
| PTC_MR | `k4_chamfer_d25` | 4 | 0.0576 | 0.1154 | 3.74 | 0.6617 | 0/2 |

The descriptive heterogeneity rule is `active >= 1.5`, `explained dispersion >= 0.15`, and `cosine silhouette >= 0.05`. Across every tested dataset/order/k combination, 19/28 pass. This supports the existence of heterogeneous token groups in many, but not all, settings.

## Analysis After the Tables

### Where the change helped

- The controlled same-run result is positive on six datasets. The largest gains are PTC_MR (+0.0320), BZR (+0.0296), ENZYMES (+0.0233), and COX2 (+0.0194). This is consistent with direct summation discarding useful component/mass information.
- `k4_chamfer_d25` wins PTC_MR, ENZYMES, and BZR. Its cross-cluster best matching tolerates imperfect global slot alignment, while the 25% direct term preserves global graph context.
- `k8_rbf05_d25` wins MUTAG, IMDB-BINARY, COX2, and DHFR. The nonlinear RBF suppresses weakly similar aligned subgraphs and the direct term reduces fragmentation risk.
- COX2 becomes the best observed model in the local baseline table: 0.8247 versus the prior 0.8160 CA-GNN/NegAug and 0.8137 fair CA-SVM.

### Where it did not clearly help

- MUTAG is effectively tied with the same-run direct reference (-0.0001) and remains below its historical CA-GNN and GraphCL. Its direct kernel already has useful global signal; extra partitioning did not improve classification.
- Relative to historical repository-selected results, only BZR and COX2 improve. The other five are lower, even though six improve against the controlled direct rerun. The direct kernels were numerically verified against the original implementation (maximum absolute error below 5e-7), so this discrepancy is not a kernel-formula mismatch; it reflects comparing a fresh deterministic rerun against older search-selected artifacts and the current modified training environment.

### Can heterogeneity explain the gains?

Not by itself. Across only seven datasets, mean silhouette versus gain has Spearman rho=-0.714 (p=0.071), and explained dispersion versus gain has rho=-0.786 (p=0.036). The association is negative rather than positive. With n=7 and scheme selection on the same datasets, this is descriptive, not causal evidence.

Kernel class-mean separation also does not consistently increase: it rises strongly for IMDB-BINARY and MUTAG, but falls slightly for several datasets that improve. Therefore the likely benefit is not simply larger same-label minus different-label kernel means. More plausibly, clustering changes local positive weights and hard-negative ordering inside WLCL; the saved aggregate results are insufficient to prove that mechanism.

## Validity and Limitations

- Full evaluation uses 50 epochs, 5 nested folds, and seed 20260712, matching the existing CA-GNN experiment family.
- The screening stage used 10-epoch/2-fold test results to select four schemes. Final values are therefore search-best and have selection bias; no claim of statistical significance is made.
- Fold-level predictions were not retained by the shared trainer, so a paired significance or error-overlap analysis cannot be performed from these artifacts. Means and standard deviations alone are not enough for that conclusion.
- KMeans is transductive over unlabeled tokens from all dataset graphs, matching the earlier context-aware kernel construction family. Labels are not used for clustering, but the broader evaluation is not a strict inductive deployment test.
- Here `subgraph embedding` means an embedding-space cluster component. It is not guaranteed to correspond to a connected node-induced subgraph, because the aggregated WL color-count representation no longer retains occurrence-to-node membership.
- `pytest -q tests` passes all 6 project tests. Unrestricted `pytest -q` is blocked at collection by duplicate `wl_test.py` module names inside two external HTML benchmark directories; this occurs before any test body runs.

## Artifacts

- Combined full rows: `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/clustered_context_gnn_full_20260810_merged/clustered_context_gnn_rows.csv`
- Summary: `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/clustered_context_gnn_full_20260810_merged/clustered_context_gnn_summary.csv`
- Cluster diagnostics: `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/clustered_context_gnn_full_20260810_merged/cluster_diagnostics.csv`
- Kernel separation: `/data2/zhzklaus/wlcl-gnn/context_aware_wl/runs/clustered_context_gnn_full_20260810_merged/kernel_separation.csv`
- Search and modification log: `context_aware_wl/CLUSTERED_CONTEXT_GNN_EXPERIMENT_LOG.md`
- Runner: `context_aware_wl/run_clustered_context_aware_gnn.py`
- Numerical tests: `tests/test_clustered_context_kernels.py`
