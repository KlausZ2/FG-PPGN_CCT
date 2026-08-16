# All Model Performance Table

Date: 2026-08-09 UTC.

`CA` means `Context-Aware`. The CA-SVM column below is the fairer
nested-selection rerun; the older search-best CA-SVM scores are not used
because they selected hyperparameters on test-fold accuracy.

Rows are datasets and columns are model/method families with completed local
results. Entries are test accuracy; values with available fold variance are
shown as `mean +/- std`. Official SSL rows (`GraphCL`, `HTML`, `SimGRACE`)
do not have parsed std in the local logs. `CA-MLP direct-sum` is mean only
because the baseline-comparison CSV stores only that mean.

All entries use ordinary accuracy. This matters for BZR and COX2, whose
majority-class accuracies are already 0.7877 and 0.7816. The protocols are not
fully identical: CA-SVM uses validation-only model selection but transductive
unlabeled kernel construction; CA-GNN and CA-MLP are current search-best values
and therefore carry test-selection bias. See `PER_DATASET_MODEL_ANALYSIS.md`.

ESAN is not included: the current ESAN rerun has only a MUTAG row and its
parsed `test_acc_mean` is `300.0`, so that parser output is invalid.

## Best Observed Model By Dataset, Including Fair CA-SVM

| Dataset | Best model overall | Performance |
|---|---|---:|
| MUTAG | GraphCL | 0.8936 |
| PTC_MR | CA-GNN/NegAug | 0.6425 +/- 0.0568 |
| ENZYMES | CA-SVM (fair selection) | 0.5367 +/- 0.0352 |
| IMDB-BINARY | CA-GNN/NegAug | 0.7530 +/- 0.0424 |
| BZR | CA-SVM (fair selection) | 0.8814 +/- 0.0203 |
| COX2 | CA-GNN/NegAug | 0.8160 +/- 0.0352 |
| DHFR | CA-SVM (fair selection) | 0.8214 +/- 0.0231 |

## Wide Performance Table

| Dataset | Best model overall | CA-SVM (fair) | CA-GNN/NegAug | CA-MLP | CA-MLP direct-sum | WLCL best | GraphCL | HTML | SimGRACE | NGNN | PPGN-style | GSN-style | DGK+SVM | GCN | GraphSAGE | GAT | GIN | PNA | DGCNN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MUTAG | GraphCL | 0.8407 +/- 0.0572 | 0.8718 +/- 0.0673 | 0.8508 +/- 0.0553 | 0.8349 | 0.8664 +/- 0.0768 | 0.8936 | 0.8719 | 0.8664 | 0.8680 +/- 0.0670 | 0.7605 +/- 0.0511 | 0.8290 +/- 0.0972 | 0.7872 +/- 0.0836 | 0.6755 +/- 0.0196 | 0.6811 +/- 0.0264 | 0.6650 +/- 0.0087 | 0.7659 +/- 0.0520 | 0.7603 +/- 0.0764 | 0.8505 +/- 0.0513 |
| PTC_MR | CA-GNN/NegAug | 0.5900 +/- 0.0475 | 0.6425 +/- 0.0568 | 0.6343 +/- 0.0555 | 0.6082 | 0.6076 +/- 0.0369 | 0.6106 | 0.5670 | 0.6248 | 0.5820 +/- 0.0790 | 0.5490 +/- 0.0891 | 0.5559 +/- 0.0654 | 0.5788 +/- 0.0277 | 0.5664 +/- 0.0548 | 0.5635 +/- 0.0480 | 0.5613 +/- 0.0451 | 0.5813 +/- 0.0217 | 0.5987 +/- 0.0399 | 0.5813 +/- 0.0667 |
| ENZYMES | CA-SVM (fair) | 0.5367 +/- 0.0352 | 0.4317 +/- 0.0564 | 0.4717 +/- 0.0314 | 0.4367 | 0.3267 +/- 0.0335 | 0.2917 | 0.3150 | 0.2783 | 0.3150 +/- 0.0760 | 0.1683 +/- 0.0193 | 0.2967 +/- 0.0504 | 0.3200 +/- 0.0323 | 0.2583 +/- 0.0558 | 0.2433 +/- 0.0153 | 0.2233 +/- 0.0382 | 0.2867 +/- 0.0407 | 0.2033 +/- 0.0296 | 0.3183 +/- 0.0509 |
| IMDB-BINARY | CA-GNN/NegAug | 0.7180 +/- 0.0314 | 0.7530 +/- 0.0424 | 0.7310 +/- 0.0180 | 0.7220 | 0.7510 +/- 0.0275 | 0.7140 | 0.7180 | 0.7150 | 0.7200 +/- 0.0410 | 0.6990 +/- 0.0357 | 0.7310 +/- 0.0206 | 0.6640 +/- 0.0231 | 0.7390 +/- 0.0328 | 0.7170 +/- 0.0277 | 0.7200 +/- 0.0274 | 0.7410 +/- 0.0287 | 0.6350 +/- 0.0444 | 0.7240 +/- 0.0150 |
| BZR | CA-SVM (fair) | 0.8814 +/- 0.0203 | 0.8667 +/- 0.0161 | 0.8568 +/- 0.0262 | 0.8321 | 0.8420 +/- 0.0207 | 0.8346 | 0.8026 | 0.8001 | 0.7980 +/- 0.0710 | 0.8024 +/- 0.0122 | 0.7802 +/- 0.0217 | 0.8495 +/- 0.0257 | 0.8097 +/- 0.0292 | 0.7852 +/- 0.0178 | 0.7877 +/- 0.0037 | 0.8222 +/- 0.0233 | 0.8024 +/- 0.0244 | 0.8026 +/- 0.0293 |
| COX2 | CA-GNN/NegAug | 0.8137 +/- 0.0184 | 0.8204 +/- 0.0405 | 0.7752 +/- 0.0177 | 0.7517 | 0.8009 +/- 0.0192 | 0.7816 | 0.7816 | 0.7858 | 0.7920 +/- 0.0500 | 0.7816 +/- 0.0041 | 0.7859 +/- 0.0109 | 0.7837 +/- 0.0108 | 0.7924 +/- 0.0188 | 0.7816 +/- 0.0079 | 0.7816 +/- 0.0041 | 0.7795 +/- 0.0306 | 0.7880 +/- 0.0040 | 0.7795 +/- 0.0075 |
| DHFR | CA-SVM (fair) | 0.8214 +/- 0.0231 | 0.7975 +/- 0.0445 | 0.8096 +/- 0.0266 | 0.7989 | 0.6931 +/- 0.0434 | 0.6706 | 0.6495 | 0.7620 | 0.6560 +/- 0.0600 | 0.6018 +/- 0.0162 | 0.7408 +/- 0.0268 | 0.8148 +/- 0.0321 | 0.6058 +/- 0.0189 | 0.5965 +/- 0.0470 | 0.6032 +/- 0.0135 | 0.6164 +/- 0.0076 | 0.6005 +/- 0.0188 | 0.6335 +/- 0.0681 |

CSV version: `context_aware_wl/all_model_performance_wide.csv`.

## Sources

- Fair CA-SVM with validation-only configuration selection:
  `context_aware_wl/FAIR_CONTEXT_WL_SVM_RESULTS.md`
- Final context-GNN/negative-augmentation:
  `context_aware_wl/negative_augmentation_best.csv`
- Context-aware MLP and direct-sum reference:
  `context_aware_wl/runs/context_mlp_combined_top1_top2_20260809/context_aware_mlp_baseline_comparison.csv`
- Previous WLCL best:
  `results/gin_gine_wl/BEST_OUR_MODEL_HYPERPARAMETERS.md`
- Official SSL / NGNN rows:
  `results/benchmarks/requested_official_models_7datasets_50ep_wide/summary.partial.csv`
- Structural fallback rows:
  `results/benchmarks/requested_structural_models_7datasets_5fold_50ep_wide/summary.partial.csv`
- Classic GNN rows:
  `results/benchmarks/classic_gnn_models_7datasets_5fold_50ep/summary.csv`
