# GIN/GINE + WL-Guided Contrastive Learning Report

## Programming / Run Record

- Using device: cuda
- Using soft-WL device: cuda
- Using PyG GINConv/GINEConv as the local GIN/GINE implementation.
- Baseline variant optimizes only cross-entropy.
- WLCL variant adds the Figure-3 projection head and WL-guided contrastive loss.
- MUTAG: selected 188/188 graphs; labels 0:63, 1:125; skipped_by_size=0.
- MUTAG: saved WL cache to results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_mutag.npz.
- MUTAG/gin/baseline: test_acc=0.7927 +/- 0.0560.
- MUTAG/gin/wlcl: test_acc=0.8033 +/- 0.0593.
- PTC_MR: selected 344/344 graphs; labels 0:192, 1:152; skipped_by_size=0.
- PTC_MR: saved WL cache to results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_ptc_mr.npz.
- PTC_MR/gin/baseline: test_acc=0.5638 +/- 0.0637.
- PTC_MR/gin/wlcl: test_acc=0.5463 +/- 0.0537.
- NCI1: selected 4110/4110 graphs; labels 0:2053, 1:2057; skipped_by_size=0.
- NCI1: saved WL cache to results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_nci1.npz.
- NCI1/gin/baseline: test_acc=0.7129 +/- 0.0272.
- NCI1/gin/wlcl: test_acc=0.7187 +/- 0.0135.
- PROTEINS: selected 1113/1113 graphs; labels 0:663, 1:450; skipped_by_size=0.
- PROTEINS: saved WL cache to results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_proteins.npz.
- PROTEINS/gin/baseline: test_acc=0.7260 +/- 0.0261.
- PROTEINS/gin/wlcl: test_acc=0.7377 +/- 0.0177.
- COLLAB: selected 5000/5000 graphs; labels 0:2600, 1:775, 2:1625; skipped_by_size=0.
- COLLAB: saved WL cache to results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_collab.npz.
- COLLAB/gin/baseline: test_acc=0.8056 +/- 0.0132.
- COLLAB/gin/wlcl: test_acc=0.8078 +/- 0.0074.
- IMDB-BINARY: selected 1000/1000 graphs; labels 0:500, 1:500; skipped_by_size=0.
- IMDB-BINARY: saved WL cache to results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_imdb_binary.npz.
- IMDB-BINARY/gin/baseline: test_acc=0.7450 +/- 0.0386.
- IMDB-BINARY/gin/wlcl: test_acc=0.7500 +/- 0.0310.
- IMDB-MULTI: selected 1500/1500 graphs; labels 0:500, 1:500, 2:500; skipped_by_size=0.
- IMDB-MULTI: saved WL cache to results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_imdb_multi.npz.
- IMDB-MULTI/gin/baseline: test_acc=0.4580 +/- 0.0159.
- IMDB-MULTI/gin/wlcl: test_acc=0.4767 +/- 0.0138.
- REDDIT-BINARY: selected 2000/2000 graphs; labels 0:1000, 1:1000; skipped_by_size=0.
- REDDIT-BINARY: saved WL cache to results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_reddit_binary.npz.
- REDDIT-BINARY/gin/baseline: test_acc=0.8290 +/- 0.0159.
- REDDIT-BINARY/gin/wlcl: test_acc=0.8435 +/- 0.0163.
- REDDIT-MULTI-5K: selected 4999/4999 graphs; labels 0:1000, 1:1000, 2:1000, 3:1000, 4:999; skipped_by_size=0.
- REDDIT-MULTI-5K: saved WL cache to results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_reddit_multi_5k.npz.
- REDDIT-MULTI-5K/gin/baseline: test_acc=0.5233 +/- 0.0135.
- REDDIT-MULTI-5K/gin/wlcl: test_acc=0.5153 +/- 0.0106.
- Saved Figure-4-style learned affinity report to results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/figure4_wl_scaler_report.png.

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

- Datasets: MUTAG, PTC_MR, NCI1, PROTEINS, COLLAB, IMDB-BINARY, IMDB-MULTI, REDDIT-BINARY, REDDIT-MULTI-5K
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
- WL orders: 1
- WL match mode: soft
- WL h1/h2/h3: 3/2/2
- Soft WL dim/epochs/samples/negatives: 64/5/64/5
- Affinity mode: fixed
- Affinity hidden/dropout/supervision: 32/0.1/0.2
- Max graphs: None
- Max nodes: None
- Max 3-WL nodes: 18
- Contrastive weight: 0.1
- Hard negative quantile: 0.9

## Performance

| Dataset | Model | Variant | Graphs | Labels | Test Acc | Val Acc | Seconds | WL Cache |
|---|---|---|---:|---|---:|---:|---:|---|
| MUTAG | gin | baseline | 188 | 0:63, 1:125 | 0.7927 +/- 0.0560 | 0.8413 +/- 0.0717 | 8.4 | `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_mutag.npz` |
| MUTAG | gin | wlcl | 188 | 0:63, 1:125 | 0.8033 +/- 0.0593 | 0.8199 +/- 0.0799 | 6.5 | `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_mutag.npz` |
| PTC_MR | gin | baseline | 344 | 0:192, 1:152 | 0.5638 +/- 0.0637 | 0.6511 +/- 0.0464 | 7.7 | `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_ptc_mr.npz` |
| PTC_MR | gin | wlcl | 344 | 0:192, 1:152 | 0.5463 +/- 0.0537 | 0.6485 +/- 0.0515 | 10.0 | `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_ptc_mr.npz` |
| NCI1 | gin | baseline | 4110 | 0:2053, 1:2057 | 0.7129 +/- 0.0272 | 0.7311 +/- 0.0134 | 76.5 | `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_nci1.npz` |
| NCI1 | gin | wlcl | 4110 | 0:2053, 1:2057 | 0.7187 +/- 0.0135 | 0.7304 +/- 0.0144 | 103.1 | `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_nci1.npz` |
| PROTEINS | gin | baseline | 1113 | 0:663, 1:450 | 0.7260 +/- 0.0261 | 0.7431 +/- 0.0205 | 21.9 | `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_proteins.npz` |
| PROTEINS | gin | wlcl | 1113 | 0:663, 1:450 | 0.7377 +/- 0.0177 | 0.7413 +/- 0.0307 | 29.8 | `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_proteins.npz` |
| COLLAB | gin | baseline | 5000 | 0:2600, 1:775, 2:1625 | 0.8056 +/- 0.0132 | 0.8158 +/- 0.0063 | 283.3 | `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_collab.npz` |
| COLLAB | gin | wlcl | 5000 | 0:2600, 1:775, 2:1625 | 0.8078 +/- 0.0074 | 0.8160 +/- 0.0049 | 259.3 | `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_collab.npz` |
| IMDB-BINARY | gin | baseline | 1000 | 0:500, 1:500 | 0.7450 +/- 0.0386 | 0.7770 +/- 0.0254 | 19.1 | `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_imdb_binary.npz` |
| IMDB-BINARY | gin | wlcl | 1000 | 0:500, 1:500 | 0.7500 +/- 0.0310 | 0.7840 +/- 0.0244 | 25.0 | `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_imdb_binary.npz` |
| IMDB-MULTI | gin | baseline | 1500 | 0:500, 1:500, 2:500 | 0.4580 +/- 0.0159 | 0.5060 +/- 0.0314 | 28.3 | `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_imdb_multi.npz` |
| IMDB-MULTI | gin | wlcl | 1500 | 0:500, 1:500, 2:500 | 0.4767 +/- 0.0138 | 0.5107 +/- 0.0243 | 37.4 | `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_imdb_multi.npz` |
| REDDIT-BINARY | gin | baseline | 2000 | 0:1000, 1:1000 | 0.8290 +/- 0.0159 | 0.8405 +/- 0.0149 | 45.5 | `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_reddit_binary.npz` |
| REDDIT-BINARY | gin | wlcl | 2000 | 0:1000, 1:1000 | 0.8435 +/- 0.0163 | 0.8480 +/- 0.0171 | 57.8 | `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_reddit_binary.npz` |
| REDDIT-MULTI-5K | gin | baseline | 4999 | 0:1000, 1:1000, 2:1000, 3:1000, 4:999 | 0.5233 +/- 0.0135 | 0.5321 +/- 0.0101 | 115.9 | `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_reddit_multi_5k.npz` |
| REDDIT-MULTI-5K | gin | wlcl | 4999 | 0:1000, 1:1000, 2:1000, 3:1000, 4:999 | 0.5153 +/- 0.0106 | 0.5211 +/- 0.0125 | 143.5 | `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_reddit_multi_5k.npz` |

## Per-Class Test Accuracy

| Dataset | Model | Variant | Class | Test Acc |
|---|---|---|---:|---:|
| MUTAG | gin | baseline | 0 | 0.7526 +/- 0.1898 |
| MUTAG | gin | baseline | 1 | 0.8160 +/- 0.0824 |
| MUTAG | gin | wlcl | 0 | 0.7667 +/- 0.1526 |
| MUTAG | gin | wlcl | 1 | 0.8240 +/- 0.0697 |
| PTC_MR | gin | baseline | 0 | 0.8076 +/- 0.1512 |
| PTC_MR | gin | baseline | 1 | 0.2557 +/- 0.0811 |
| PTC_MR | gin | wlcl | 0 | 0.8024 +/- 0.1680 |
| PTC_MR | gin | wlcl | 1 | 0.2226 +/- 0.1300 |
| NCI1 | gin | baseline | 0 | 0.7657 +/- 0.0606 |
| NCI1 | gin | baseline | 1 | 0.6602 +/- 0.0135 |
| NCI1 | gin | wlcl | 0 | 0.7769 +/- 0.0438 |
| NCI1 | gin | wlcl | 1 | 0.6607 +/- 0.0461 |
| PROTEINS | gin | baseline | 0 | 0.8552 +/- 0.0306 |
| PROTEINS | gin | baseline | 1 | 0.5356 +/- 0.0853 |
| PROTEINS | gin | wlcl | 0 | 0.8793 +/- 0.0265 |
| PROTEINS | gin | wlcl | 1 | 0.5289 +/- 0.0547 |
| COLLAB | gin | baseline | 0 | 0.7973 +/- 0.0267 |
| COLLAB | gin | baseline | 1 | 0.7677 +/- 0.0280 |
| COLLAB | gin | baseline | 2 | 0.8369 +/- 0.0219 |
| COLLAB | gin | wlcl | 0 | 0.7977 +/- 0.0184 |
| COLLAB | gin | wlcl | 1 | 0.8039 +/- 0.0630 |
| COLLAB | gin | wlcl | 2 | 0.8258 +/- 0.0121 |
| IMDB-BINARY | gin | baseline | 0 | 0.6900 +/- 0.0940 |
| IMDB-BINARY | gin | baseline | 1 | 0.8000 +/- 0.0390 |
| IMDB-BINARY | gin | wlcl | 0 | 0.7060 +/- 0.0582 |
| IMDB-BINARY | gin | wlcl | 1 | 0.7940 +/- 0.0647 |
| IMDB-MULTI | gin | baseline | 0 | 0.1800 +/- 0.0597 |
| IMDB-MULTI | gin | baseline | 1 | 0.6240 +/- 0.0855 |
| IMDB-MULTI | gin | baseline | 2 | 0.5700 +/- 0.0460 |
| IMDB-MULTI | gin | wlcl | 0 | 0.2200 +/- 0.1047 |
| IMDB-MULTI | gin | wlcl | 1 | 0.6800 +/- 0.0551 |
| IMDB-MULTI | gin | wlcl | 2 | 0.5300 +/- 0.0856 |
| REDDIT-BINARY | gin | baseline | 0 | 0.8020 +/- 0.0432 |
| REDDIT-BINARY | gin | baseline | 1 | 0.8560 +/- 0.0323 |
| REDDIT-BINARY | gin | wlcl | 0 | 0.8090 +/- 0.0628 |
| REDDIT-BINARY | gin | wlcl | 1 | 0.8780 +/- 0.0420 |
| REDDIT-MULTI-5K | gin | baseline | 0 | 0.7520 +/- 0.0385 |
| REDDIT-MULTI-5K | gin | baseline | 1 | 0.4930 +/- 0.0481 |
| REDDIT-MULTI-5K | gin | baseline | 2 | 0.3470 +/- 0.0639 |
| REDDIT-MULTI-5K | gin | baseline | 3 | 0.7320 +/- 0.0260 |
| REDDIT-MULTI-5K | gin | baseline | 4 | 0.2922 +/- 0.0313 |
| REDDIT-MULTI-5K | gin | wlcl | 0 | 0.7390 +/- 0.0585 |
| REDDIT-MULTI-5K | gin | wlcl | 1 | 0.4310 +/- 0.1002 |
| REDDIT-MULTI-5K | gin | wlcl | 2 | 0.3720 +/- 0.0583 |
| REDDIT-MULTI-5K | gin | wlcl | 3 | 0.7120 +/- 0.0375 |
| REDDIT-MULTI-5K | gin | wlcl | 4 | 0.3223 +/- 0.0425 |

## Per-Class Delta Vs Baseline

| Dataset | Model | Variant | Class | Baseline | Variant | Delta |
|---|---|---|---:|---:|---:|---:|
| MUTAG | gin | wlcl | 0 | 0.7526 | 0.7667 | 0.0141 |
| MUTAG | gin | wlcl | 1 | 0.8160 | 0.8240 | 0.0080 |
| PTC_MR | gin | wlcl | 0 | 0.8076 | 0.8024 | -0.0051 |
| PTC_MR | gin | wlcl | 1 | 0.2557 | 0.2226 | -0.0331 |
| NCI1 | gin | wlcl | 0 | 0.7657 | 0.7769 | 0.0112 |
| NCI1 | gin | wlcl | 1 | 0.6602 | 0.6607 | 0.0005 |
| PROTEINS | gin | wlcl | 0 | 0.8552 | 0.8793 | 0.0241 |
| PROTEINS | gin | wlcl | 1 | 0.5356 | 0.5289 | -0.0067 |
| COLLAB | gin | wlcl | 0 | 0.7973 | 0.7977 | 0.0004 |
| COLLAB | gin | wlcl | 1 | 0.7677 | 0.8039 | 0.0361 |
| COLLAB | gin | wlcl | 2 | 0.8369 | 0.8258 | -0.0111 |
| IMDB-BINARY | gin | wlcl | 0 | 0.6900 | 0.7060 | 0.0160 |
| IMDB-BINARY | gin | wlcl | 1 | 0.8000 | 0.7940 | -0.0060 |
| IMDB-MULTI | gin | wlcl | 0 | 0.1800 | 0.2200 | 0.0400 |
| IMDB-MULTI | gin | wlcl | 1 | 0.6240 | 0.6800 | 0.0560 |
| IMDB-MULTI | gin | wlcl | 2 | 0.5700 | 0.5300 | -0.0400 |
| REDDIT-BINARY | gin | wlcl | 0 | 0.8020 | 0.8090 | 0.0070 |
| REDDIT-BINARY | gin | wlcl | 1 | 0.8560 | 0.8780 | 0.0220 |
| REDDIT-MULTI-5K | gin | wlcl | 0 | 0.7520 | 0.7390 | -0.0130 |
| REDDIT-MULTI-5K | gin | wlcl | 1 | 0.4930 | 0.4310 | -0.0620 |
| REDDIT-MULTI-5K | gin | wlcl | 2 | 0.3470 | 0.3720 | 0.0250 |
| REDDIT-MULTI-5K | gin | wlcl | 3 | 0.7320 | 0.7120 | -0.0200 |
| REDDIT-MULTI-5K | gin | wlcl | 4 | 0.2922 | 0.3223 | 0.0301 |

## WL Kernel Label Covariance Matrices

### COLLAB

- Label distribution: 0:2600, 1:775, 2:1625
- Covariance plot: `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_cov_collab.png`
- Hard-negative thresholds: `[[0.969565749168396], [0.9745608568191528], [0.9489589929580688]]`
- Informativeness metric: `scaler[c,k] = clip((C_k[c,c] - max_{d!=c} C_k[c,d]) / (1 - max_{d!=c} C_k[c,d]), 0, 1)`

#### Soft 1-WL
```text
            0        1        2
   0    0.909    0.933    0.813
   1    0.933    0.964    0.829
   2    0.813    0.829    0.752
```

#### Class/K-WL Scalers

| Class | Soft 1-WL |
|---:|---:|
| 0 | 0.0000 |
| 1 | 0.4569 |
| 2 | 0.0000 |

### IMDB_BINARY

- Label distribution: 0:500, 1:500
- Covariance plot: `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_cov_imdb_binary.png`
- Hard-negative thresholds: `[[0.8577936887741089], [0.8577936887741089]]`
- Informativeness metric: `scaler[c,k] = clip((C_k[c,c] - max_{d!=c} C_k[c,d]) / (1 - max_{d!=c} C_k[c,d]), 0, 1)`

#### Soft 1-WL
```text
            0        1
   0    0.754    0.758
   1    0.758    0.774
```

#### Class/K-WL Scalers

| Class | Soft 1-WL |
|---:|---:|
| 0 | 0.0000 |
| 1 | 0.0671 |

### IMDB_MULTI

- Label distribution: 0:500, 1:500, 2:500
- Covariance plot: `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_cov_imdb_multi.png`
- Hard-negative thresholds: `[[0.8251826167106628], [0.8327460885047913], [0.8174253702163696]]`
- Informativeness metric: `scaler[c,k] = clip((C_k[c,c] - max_{d!=c} C_k[c,d]) / (1 - max_{d!=c} C_k[c,d]), 0, 1)`

#### Soft 1-WL
```text
            0        1        2
   0    0.706    0.707    0.697
   1    0.707    0.716    0.696
   2    0.697    0.696    0.695
```

#### Class/K-WL Scalers

| Class | Soft 1-WL |
|---:|---:|
| 0 | 0.0000 |
| 1 | 0.0318 |
| 2 | 0.0000 |

### MUTAG

- Label distribution: 0:63, 1:125
- Covariance plot: `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_cov_mutag.png`
- Hard-negative thresholds: `[[0.9699440598487854], [0.9699440598487854]]`
- Informativeness metric: `scaler[c,k] = clip((C_k[c,c] - max_{d!=c} C_k[c,d]) / (1 - max_{d!=c} C_k[c,d]), 0, 1)`

#### Soft 1-WL
```text
            0        1
   0    0.906    0.907
   1    0.907    0.945
```

#### Class/K-WL Scalers

| Class | Soft 1-WL |
|---:|---:|
| 0 | 0.0000 |
| 1 | 0.4119 |

### NCI1

- Label distribution: 0:2053, 1:2057
- Covariance plot: `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_cov_nci1.png`
- Hard-negative thresholds: `[[0.9802312254905701], [0.9802312254905701]]`
- Informativeness metric: `scaler[c,k] = clip((C_k[c,c] - max_{d!=c} C_k[c,d]) / (1 - max_{d!=c} C_k[c,d]), 0, 1)`

#### Soft 1-WL
```text
            0        1
   0    0.942    0.941
   1    0.941    0.944
```

#### Class/K-WL Scalers

| Class | Soft 1-WL |
|---:|---:|
| 0 | 0.0156 |
| 1 | 0.0580 |

### PROTEINS

- Label distribution: 0:663, 1:450
- Covariance plot: `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_cov_proteins.png`
- Hard-negative thresholds: `[[0.956003725528717], [0.956003725528717]]`
- Informativeness metric: `scaler[c,k] = clip((C_k[c,c] - max_{d!=c} C_k[c,d]) / (1 - max_{d!=c} C_k[c,d]), 0, 1)`

#### Soft 1-WL
```text
            0        1
   0    0.908    0.870
   1    0.870    0.839
```

#### Class/K-WL Scalers

| Class | Soft 1-WL |
|---:|---:|
| 0 | 0.2895 |
| 1 | 0.0000 |

### PTC_MR

- Label distribution: 0:192, 1:152
- Covariance plot: `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_cov_ptc_mr.png`
- Hard-negative thresholds: `[[0.9386798739433289], [0.9386798739433289]]`
- Informativeness metric: `scaler[c,k] = clip((C_k[c,c] - max_{d!=c} C_k[c,d]) / (1 - max_{d!=c} C_k[c,d]), 0, 1)`

#### Soft 1-WL
```text
            0        1
   0    0.811    0.786
   1    0.786    0.766
```

#### Class/K-WL Scalers

| Class | Soft 1-WL |
|---:|---:|
| 0 | 0.1167 |
| 1 | 0.0000 |

### REDDIT_BINARY

- Label distribution: 0:1000, 1:1000
- Covariance plot: `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_cov_reddit_binary.png`
- Hard-negative thresholds: `[[0.9909775853157043], [0.9909775853157043]]`
- Informativeness metric: `scaler[c,k] = clip((C_k[c,c] - max_{d!=c} C_k[c,d]) / (1 - max_{d!=c} C_k[c,d]), 0, 1)`

#### Soft 1-WL
```text
            0        1
   0    0.952    0.964
   1    0.964    0.977
```

#### Class/K-WL Scalers

| Class | Soft 1-WL |
|---:|---:|
| 0 | 0.0000 |
| 1 | 0.3589 |

### REDDIT_MULTI_5K

- Label distribution: 0:1000, 1:1000, 2:1000, 3:1000, 4:999
- Covariance plot: `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/wl_cov_reddit_multi_5k.png`
- Hard-negative thresholds: `[[0.9938493967056274], [0.9920793175697327], [0.9931516647338867], [0.9901207685470581], [0.9924710988998413]]`
- Informativeness metric: `scaler[c,k] = clip((C_k[c,c] - max_{d!=c} C_k[c,d]) / (1 - max_{d!=c} C_k[c,d]), 0, 1)`

#### Soft 1-WL
```text
            0        1        2        3        4
   0    0.989    0.981    0.987    0.981    0.986
   1    0.981    0.975    0.979    0.974    0.978
   2    0.987    0.979    0.985    0.979    0.984
   3    0.981    0.974    0.979    0.974    0.978
   4    0.986    0.978    0.984    0.978    0.983
```

#### Class/K-WL Scalers

| Class | Soft 1-WL |
|---:|---:|
| 0 | 0.1548 |
| 1 | 0.0000 |
| 2 | 0.0000 |
| 3 | 0.0000 |
| 4 | 0.0000 |


## Output Files

- Summary CSV: `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/summary.csv`
- Summary JSON: `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/summary.json`
- Figure-4 PNG: `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/figure4_wl_scaler_report.png`
- This report: `results/gin_gine_wl/allgraphs_soft_wl1_h3_all9_5fold_50ep/GIN_GINE_WL_REPORT.md`