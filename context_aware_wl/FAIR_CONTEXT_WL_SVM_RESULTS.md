# Fair Context-Aware WL-SVM Results

Date: 2026-08-09 UTC.

This rerun removes the main fairness issue from the earlier context WL-SVM
table: hyperparameters are no longer selected by test-fold accuracy. For each
outer fold, the script selects the context/WL/SVM configuration on the
validation fold only, then evaluates that selected configuration once on the
held-out test fold.

Important caveat: the context kernel is still built transductively from all
graph structures. Test labels are not used for SVM fitting or hyperparameter
selection, but WL color dictionaries, IDF-style statistics, and co-occurrence
color embeddings are still constructed over the dataset graph structures.

## Protocol

- Script: `context_aware_wl/run_context_wl_svm_fair.py`
- Run: `context_aware_wl/runs/fair_context_wl_svm_nested_seed20260809/`
- Split: 5-fold train/validation/test, seed `20260809`
- Selection: validation accuracy per outer fold
- Final test: train SVM on train+validation with the selected fold config,
  evaluate once on test
- Variants: `ca_random_graph`, `ca_cooccur_graph`, `ca_tfidf_cooccur`,
  `ca_cooccur_blend`
- Grid: weights `0/0.5/1`, context blends `0/0.5`, gamma `1/2`,
  SVM C `1/10/100`

## Main Comparison

| Dataset | Fair Context WL-SVM | Old Search-Best Context WL-SVM | Context-GNN/NegAug | Best Non-Context | Previous WLCL | Classic GNN Best |
|---|---:|---:|---:|---:|---:|---:|
| MUTAG | **0.8407 +/- 0.0572** | 0.9094 +/- 0.0223 | context-GNN DGCNN/ca_sep 0.8718 +/- 0.0673 | GraphCL 0.8936 | DGCNN+soft WLCL 0.8664 +/- 0.0768 | DGCNN 0.8505 +/- 0.0513 |
| PTC_MR | **0.5900 +/- 0.0475** | 0.7064 +/- 0.0344 | context-GNN/micro_hard DGCNN/ca_sep 0.6425 +/- 0.0568 | SimGRACE 0.6248 | GIN+hard WLCL 0.6076 +/- 0.0369 | PNA 0.5987 +/- 0.0399 |
| ENZYMES | **0.5367 +/- 0.0352** | 0.5983 +/- 0.0266 | context-GNN/low_hard DGCNN/ca_learned 0.4267 +/- 0.0546 | GIN+soft WLCL 0.3267 +/- 0.0335 | GIN+soft WLCL 0.3267 +/- 0.0335 | DGCNN 0.3183 +/- 0.0509 |
| IMDB-BINARY | **0.7180 +/- 0.0314** | 0.7470 +/- 0.0075 | context-GNN GCN/ca_learned 0.7530 +/- 0.0424 | GIN+soft WLCL 0.7510 +/- 0.0275 | GIN+soft WLCL 0.7510 +/- 0.0275 | GIN 0.7410 +/- 0.0287 |
| BZR | **0.8814 +/- 0.0203** | 0.9012 +/- 0.0078 | context-GNN GINE/ca_sep 0.8642 +/- 0.0351 | DGK+SVM 0.8495 +/- 0.0257 | GIN+hard WLCL 0.8420 +/- 0.0207 | GIN 0.8222 +/- 0.0233 |
| COX2 | **0.8137 +/- 0.0184** | 0.8501 +/- 0.0150 | context-GNN GCN/ca_learned 0.8160 +/- 0.0352 | GIN+soft WLCL 0.8009 +/- 0.0192 | GIN+soft WLCL 0.8009 +/- 0.0192 | GCN 0.7924 +/- 0.0188 |
| DHFR | **0.8214 +/- 0.0231** | 0.8598 +/- 0.0283 | context-GNN GIN/ca_sep 0.7963 +/- 0.0285 | DGK+SVM 0.8148 +/- 0.0321 | GIN+soft WLCL 0.6931 +/- 0.0434 | DGCNN 0.6335 +/- 0.0681 |

## Takeaways

- The old context WL-SVM headline numbers were optimistic. Every dataset drops
  after test-fold model selection is removed.
- The method is still genuinely strong on ENZYMES, BZR, COX2, and DHFR under
  this fairer selection protocol.
- It no longer beats the strongest listed baselines on MUTAG, PTC_MR, or
  IMDB-BINARY.
- The remaining caveat is transductive unsupervised kernel construction. A
  stricter fully inductive rerun would need fold-local WL color dictionaries,
  fold-local IDF/co-occurrence fitting, and transform logic for validation/test
  graphs.

## Artifacts

- Full report:
  `context_aware_wl/runs/fair_context_wl_svm_nested_seed20260809/FAIR_CONTEXT_WL_SVM_REPORT.md`
- Summary CSV:
  `context_aware_wl/runs/fair_context_wl_svm_nested_seed20260809/fair_context_wl_svm_summary.csv`
- Per-fold selected configs:
  `context_aware_wl/runs/fair_context_wl_svm_nested_seed20260809/fair_context_wl_svm_rows.csv`
- Run args:
  `context_aware_wl/runs/fair_context_wl_svm_nested_seed20260809/run_args.json`
