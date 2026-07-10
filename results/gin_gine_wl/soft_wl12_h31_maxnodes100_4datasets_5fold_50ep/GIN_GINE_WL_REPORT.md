# GIN/GINE + WL-Guided Contrastive Learning Report

## Programming / Run Record

- Using device: cuda
- Using soft-WL device: cuda
- Using PyG GINConv/GINEConv as the local GIN/GINE implementation.
- Baseline variant optimizes only cross-entropy.
- WLCL variant adds the Figure-3 projection head and WL-guided contrastive loss.
- MUTAG: selected 188/188 graphs; labels 0:63, 1:125; skipped_by_size=0.
- MUTAG: saved WL cache to results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/wl_mutag.npz.
- MUTAG/gin/baseline: test_acc=0.7873 +/- 0.0604.
- MUTAG/gin/wlcl: test_acc=0.7872 +/- 0.0606.
- PTC_MR: selected 344/344 graphs; labels 0:192, 1:152; skipped_by_size=0.
- PTC_MR: saved WL cache to results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/wl_ptc_mr.npz.
- PTC_MR/gin/baseline: test_acc=0.5580 +/- 0.0512.
- PTC_MR/gin/wlcl: test_acc=0.5554 +/- 0.0621.
- PROTEINS: selected 1046/1113 graphs; labels 0:601, 1:445; skipped_by_size=67.
- PROTEINS: saved WL cache to results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/wl_proteins.npz.
- PROTEINS/gin/baseline: test_acc=0.6969 +/- 0.0396.
- PROTEINS/gin/wlcl: test_acc=0.7170 +/- 0.0355.
- IMDB-BINARY: selected 999/1000 graphs; labels 0:499, 1:500; skipped_by_size=1.
- IMDB-BINARY: saved WL cache to results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/wl_imdb_binary.npz.
- IMDB-BINARY/gin/baseline: test_acc=0.7437 +/- 0.0285.
- IMDB-BINARY/gin/wlcl: test_acc=0.7387 +/- 0.0211.
- Saved Figure-4-style learned affinity report to results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/figure4_wl_scaler_report.png.

## Assumed Formulas

The shared encoder follows the requested Figure 3 structure: `G -> encoder -> h_G`, then `h_G -> classifier -> y_hat` and `h_G -> projection head -> z_G`.

When `--affinity-mode learned` is enabled, WLCL uses a learned pair-level structural affinity gate:

```text
x_ij = [K_ij^1WL, K_ij^2WL, K_ij^3WL, |cc_i-cc_j|, |log n_i-log n_j|, |tri_i-tri_j|, |cycle_i-cycle_j|]
a_ij = sigmoid(MLP(x_ij))
q_ij = a_ij / sum_p a_ip  for same-label positives p != i
```

The affinity head is trained only as a pair-similarity/gating module. It is not used at inference, and it does not replace the graph classifier head.

When `--wl-match-mode soft` is enabled, each WL color receives a learned embedding from sampled same-graph color co-occurrence. The active WL kernel is the shifted cosine between graph color-embedding sums:

```text
s_G = sum_c count_G(c) e_c
K_soft(G,H) = 0.5 * (cos(s_G, s_H) + 1)
```

For class `c` and WL order `k`, informativeness is computed from the WL-label covariance matrix:

```text
C_k[a,b] = mean K_k(i,j | y_i=a, y_j=b)
b* = argmax_{b != c} C_k[c,b]
scaler_{c,k} = clip((C_k[c,c] - C_k[c,b*]) / (1 - C_k[c,b*]), 0, 1)
```

Each WL order keeps its own unnormalized scaler. If all scalers for a class are zero, examples of that class do not contribute to WLCL and are trained only by cross-entropy.

```text
L_WLCL = sum_{i,k} scaler_{y_i,k} L_{i,k} / sum_{i,k} scaler_{y_i,k}
```

For anchor `i` and order `k`, the same-label positive distribution is:

```text
q_{i,j,k} = exp(K_k(i,j) / tau_wl) / sum_{p: y_p=y_i, p!=i} exp(K_k(i,p) / tau_wl)
L_{i,k} = - sum_j q_{i,j,k} log softmax((z_i dot z_j) / tau)_j
```

Hard negatives are per-class/per-k different-label pairs whose `K_k(i,j)` is above the configured class/order quantile. Their logits receive an extra denominator boost, and an additional margin term pushes cosine similarity below `m`:

```text
r_{i,j,k} = clip((K_k(i,j) - q_hard[y_i,k]) / (1 - q_hard[y_i,k]), 0, 1)
logit_{i,j} += beta_hard r_{i,j}  for y_i != y_j
L_hard = mean_{hard i,j} r_{i,j} max(0, cos(z_i,z_j) - m)^2
L_total = CE(y_hat, y) + lambda_contrastive * (L_wl-pos + lambda_hard * L_hard)
```

During inference only the classifier head is used.

## Configuration

- Datasets: MUTAG, PTC_MR, PROTEINS, IMDB-BINARY
- Mode: both
- Models: gin
- Epochs: 50
- Splits: 1
- CV folds: 5
- CV protocol: nested
- Batch size: 128
- Hidden dim / layers: 64 / 3
- Feature policy: gin-paper
- Pooling: auto
- Node label mask: none
- WL orders: 1, 2
- WL match mode: soft
- WL h1/h2/h3: 3/1/2
- Soft WL dim/epochs/samples/negatives: 64/5/64/5
- Affinity mode: fixed
- Affinity hidden/dropout/supervision: 32/0.1/0.2
- Max graphs: None
- Max nodes: 100
- Max 3-WL nodes: 18
- Contrastive weight: 0.1
- Hard negative quantile: 0.9

## Performance

| Dataset | Model | Variant | Graphs | Labels | Test Acc | Val Acc | Seconds | WL Cache |
|---|---|---|---:|---|---:|---:|---:|---|
| MUTAG | gin | baseline | 188 | 0:63, 1:125 | 0.7873 +/- 0.0604 | 0.8307 +/- 0.0850 | 6.2 | `results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/wl_mutag.npz` |
| MUTAG | gin | wlcl | 188 | 0:63, 1:125 | 0.7872 +/- 0.0606 | 0.8252 +/- 0.0730 | 7.1 | `results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/wl_mutag.npz` |
| PTC_MR | gin | baseline | 344 | 0:192, 1:152 | 0.5580 +/- 0.0512 | 0.6423 +/- 0.0477 | 7.7 | `results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/wl_ptc_mr.npz` |
| PTC_MR | gin | wlcl | 344 | 0:192, 1:152 | 0.5554 +/- 0.0621 | 0.6482 +/- 0.0437 | 11.5 | `results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/wl_ptc_mr.npz` |
| PROTEINS | gin | baseline | 1046 | 0:601, 1:445 | 0.6969 +/- 0.0396 | 0.7285 +/- 0.0260 | 20.1 | `results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/wl_proteins.npz` |
| PROTEINS | gin | wlcl | 1046 | 0:601, 1:445 | 0.7170 +/- 0.0355 | 0.7218 +/- 0.0254 | 29.9 | `results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/wl_proteins.npz` |
| IMDB-BINARY | gin | baseline | 999 | 0:499, 1:500 | 0.7437 +/- 0.0285 | 0.7668 +/- 0.0248 | 18.5 | `results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/wl_imdb_binary.npz` |
| IMDB-BINARY | gin | wlcl | 999 | 0:499, 1:500 | 0.7387 +/- 0.0211 | 0.7728 +/- 0.0209 | 28.6 | `results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/wl_imdb_binary.npz` |

## Per-Class Test Accuracy

| Dataset | Model | Variant | Class | Test Acc |
|---|---|---|---:|---:|
| MUTAG | gin | baseline | 0 | 0.7359 +/- 0.1779 |
| MUTAG | gin | baseline | 1 | 0.8160 +/- 0.0824 |
| MUTAG | gin | wlcl | 0 | 0.7346 +/- 0.1627 |
| MUTAG | gin | wlcl | 1 | 0.8160 +/- 0.0824 |
| PTC_MR | gin | baseline | 0 | 0.7868 +/- 0.1536 |
| PTC_MR | gin | baseline | 1 | 0.2688 +/- 0.0969 |
| PTC_MR | gin | wlcl | 0 | 0.7455 +/- 0.1739 |
| PTC_MR | gin | wlcl | 1 | 0.3151 +/- 0.0907 |
| PROTEINS | gin | baseline | 0 | 0.8436 +/- 0.0358 |
| PROTEINS | gin | baseline | 1 | 0.4989 +/- 0.0976 |
| PROTEINS | gin | wlcl | 0 | 0.8469 +/- 0.0352 |
| PROTEINS | gin | wlcl | 1 | 0.5416 +/- 0.0621 |
| IMDB-BINARY | gin | baseline | 0 | 0.7194 +/- 0.0747 |
| IMDB-BINARY | gin | baseline | 1 | 0.7680 +/- 0.0426 |
| IMDB-BINARY | gin | wlcl | 0 | 0.6973 +/- 0.0961 |
| IMDB-BINARY | gin | wlcl | 1 | 0.7800 +/- 0.0559 |

## Per-Class Delta Vs Baseline

| Dataset | Model | Variant | Class | Baseline | Variant | Delta |
|---|---|---|---:|---:|---:|---:|
| MUTAG | gin | wlcl | 0 | 0.7359 | 0.7346 | -0.0013 |
| MUTAG | gin | wlcl | 1 | 0.8160 | 0.8160 | 0.0000 |
| PTC_MR | gin | wlcl | 0 | 0.7868 | 0.7455 | -0.0413 |
| PTC_MR | gin | wlcl | 1 | 0.2688 | 0.3151 | 0.0462 |
| PROTEINS | gin | wlcl | 0 | 0.8436 | 0.8469 | 0.0033 |
| PROTEINS | gin | wlcl | 1 | 0.4989 | 0.5416 | 0.0427 |
| IMDB-BINARY | gin | wlcl | 0 | 0.7194 | 0.6973 | -0.0221 |
| IMDB-BINARY | gin | wlcl | 1 | 0.7680 | 0.7800 | 0.0120 |

## WL Kernel Label Covariance Matrices

### IMDB_BINARY

- Label distribution: 0:499, 1:500
- Covariance plot: `results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/wl_cov_imdb_binary.png`
- Hard-negative thresholds: `[[0.8590180277824402, 0.9518755078315735], [0.8590180277824402, 0.9518755078315735]]`
- Informativeness metric: `scaler[c,k] = clip((C_k[c,c] - max_{d!=c} C_k[c,d]) / (1 - max_{d!=c} C_k[c,d]), 0, 1)`

#### Soft 1-WL
```text
            0        1
   0    0.755    0.758
   1    0.758    0.774
```

#### Soft 2-WL
```text
            0        1
   0    0.896    0.892
   1    0.892    0.892
```

#### Class/K-WL Scalers

| Class | Soft 1-WL | Soft 2-WL |
|---:|---:|---:|
| 0 | 0.0000 | 0.0348 |
| 1 | 0.0657 | 0.0000 |

### MUTAG

- Label distribution: 0:63, 1:125
- Covariance plot: `results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/wl_cov_mutag.png`
- Hard-negative thresholds: `[[0.9699440598487854, 0.9523189067840576], [0.9699440598487854, 0.9523189067840576]]`
- Informativeness metric: `scaler[c,k] = clip((C_k[c,c] - max_{d!=c} C_k[c,d]) / (1 - max_{d!=c} C_k[c,d]), 0, 1)`

#### Soft 1-WL
```text
            0        1
   0    0.906    0.907
   1    0.907    0.945
```

#### Soft 2-WL
```text
            0        1
   0    0.927    0.917
   1    0.917    0.923
```

#### Class/K-WL Scalers

| Class | Soft 1-WL | Soft 2-WL |
|---:|---:|---:|
| 0 | 0.0000 | 0.1294 |
| 1 | 0.4119 | 0.0821 |

### PROTEINS

- Label distribution: 0:601, 1:445
- Covariance plot: `results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/wl_cov_proteins.png`
- Hard-negative thresholds: `[[0.9518510103225708, 0.9870215654373169], [0.9518510103225708, 0.9870215654373169]]`
- Informativeness metric: `scaler[c,k] = clip((C_k[c,c] - max_{d!=c} C_k[c,d]) / (1 - max_{d!=c} C_k[c,d]), 0, 1)`

#### Soft 1-WL
```text
            0        1
   0    0.899    0.861
   1    0.861    0.830
```

#### Soft 2-WL
```text
            0        1
   0    0.944    0.902
   1    0.902    0.876
```

#### Class/K-WL Scalers

| Class | Soft 1-WL | Soft 2-WL |
|---:|---:|---:|
| 0 | 0.2757 | 0.4233 |
| 1 | 0.0000 | 0.0000 |

### PTC_MR

- Label distribution: 0:192, 1:152
- Covariance plot: `results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/wl_cov_ptc_mr.png`
- Hard-negative thresholds: `[[0.9386798739433289, 0.9477097988128662], [0.9386798739433289, 0.9477097988128662]]`
- Informativeness metric: `scaler[c,k] = clip((C_k[c,c] - max_{d!=c} C_k[c,d]) / (1 - max_{d!=c} C_k[c,d]), 0, 1)`

#### Soft 1-WL
```text
            0        1
   0    0.811    0.786
   1    0.786    0.766
```

#### Soft 2-WL
```text
            0        1
   0    0.847    0.822
   1    0.822    0.803
```

#### Class/K-WL Scalers

| Class | Soft 1-WL | Soft 2-WL |
|---:|---:|---:|
| 0 | 0.1167 | 0.1401 |
| 1 | 0.0000 | 0.0000 |


## Output Files

- Summary CSV: `results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/summary.csv`
- Summary JSON: `results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/summary.json`
- Figure-4 PNG: `results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/figure4_wl_scaler_report.png`
- This report: `results/gin_gine_wl/soft_wl12_h31_maxnodes100_4datasets_5fold_50ep/GIN_GINE_WL_REPORT.md`