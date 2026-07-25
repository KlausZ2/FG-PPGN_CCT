# Running Context-Aware WL-SVM Searches

Started on 2026-07-25 UTC.

## Main Batch

Batch directory:

`context_aware_wl/runs/other_datasets_context_svm_20260725_164619`

Datasets:

| Dataset | PID | GPU | Run Dir |
|---|---:|---:|---|
| PTC_MR | 3730610 | 2 | `context_aware_wl/runs/other_datasets_context_svm_20260725_164619_ptc_mr` |
| BZR | 3730611 | 3 | `context_aware_wl/runs/other_datasets_context_svm_20260725_164619_bzr` |
| COX2 | 3730612 | 4 | `context_aware_wl/runs/other_datasets_context_svm_20260725_164619_cox2` |
| DHFR | 3730613 | 5 | `context_aware_wl/runs/other_datasets_context_svm_20260725_164619_dhfr` |
| ENZYMES | 3730614 | 6 | `context_aware_wl/runs/other_datasets_context_svm_20260725_164619_enzymes` |
| IMDB-BINARY | 3730615 | 7 | `context_aware_wl/runs/other_datasets_context_svm_20260725_164619_imdb_binary` |

## Extra Random-Mask Batch

Batch directory:

`context_aware_wl/runs/other_datasets_context_svm_random_extra_20260725_164724`

Datasets:

| Dataset | PID | GPU | Run Dir |
|---|---:|---:|---|
| PTC_MR | 3731425 | 2 | `context_aware_wl/runs/other_datasets_context_svm_random_extra_20260725_164724_ptc_mr` |
| BZR | 3731426 | 3 | `context_aware_wl/runs/other_datasets_context_svm_random_extra_20260725_164724_bzr` |
| COX2 | 3731427 | 4 | `context_aware_wl/runs/other_datasets_context_svm_random_extra_20260725_164724_cox2` |
| DHFR | 3731428 | 5 | `context_aware_wl/runs/other_datasets_context_svm_random_extra_20260725_164724_dhfr` |
| ENZYMES | 3731429 | 6 | `context_aware_wl/runs/other_datasets_context_svm_random_extra_20260725_164724_enzymes` |

## Search Space

The searches enumerate or sample:

- WL depths: dataset-specific `h1` and `h2` ranges.
- Node-label masks: presets plus random masks; PTC_MR main batch also includes singleton masks.
- Kernel variants: `ca_random_graph`, `ca_cooccur_graph`, `ca_tfidf_cooccur`, `ca_cooccur_blend`.
- 1-WL/2-WL mixture weight.
- Context/hard-kernel blend.
- Kernel sharpening exponent `gamma`.
- SVM regularization `C`.

## Monitor

```bash
ps -p 3730610,3730611,3730612,3730613,3730614,3730615,3731425,3731426,3731427,3731428,3731429 -o pid,stat,pcpu,pmem,args
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits
tail -f context_aware_wl/runs/other_datasets_context_svm_20260725_164619/imdb_binary.log
```

Partial result CSVs appear as:

`context_aware_wl/runs/<run-name>/hunt_rows.partial.csv`
