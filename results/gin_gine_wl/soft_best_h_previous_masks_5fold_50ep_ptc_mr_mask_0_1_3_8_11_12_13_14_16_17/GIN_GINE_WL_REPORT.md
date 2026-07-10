# GIN/GINE + WL-Guided Contrastive Learning Report

## Programming / Run Record

- Using device: cuda
- Using soft-WL device: cuda
- Using PyG GINConv/GINEConv as the local GIN/GINE implementation.
- Baseline variant optimizes only cross-entropy.
- WLCL variant adds the Figure-3 projection head and WL-guided contrastive loss.
- PTC_MR: selected 344/344 graphs; labels 0:192, 1:152; skipped_by_size=0.
- PTC_MR: saved WL cache to results/gin_gine_wl/soft_best_h_previous_masks_5fold_50ep_ptc_mr_mask_0_1_3_8_11_12_13_14_16_17/wl_ptc_mr.npz.
- PTC_MR/gin/wlcl: test_acc=0.5608 +/- 0.0390.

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

- Datasets: PTC_MR
- Mode: wlcl
- Models: gin
- Epochs: 50
- Splits: 1
- CV folds: 5
- CV protocol: nested
- Batch size: 128
- Hidden dim / layers: 64 / 3
- Feature policy: gin-paper
- Pooling: auto
- Node label mask: mask_0_1_3_8_11_12_13_14_16_17
- WL orders: 1, 2
- WL match mode: soft
- WL h1/h2/h3: 7/4/2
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
| PTC_MR | gin | wlcl | 344 | 0:192, 1:152 | 0.5608 +/- 0.0390 | 0.6076 +/- 0.0460 | 13.5 | `results/gin_gine_wl/soft_best_h_previous_masks_5fold_50ep_ptc_mr_mask_0_1_3_8_11_12_13_14_16_17/wl_ptc_mr.npz` |

## Per-Class Test Accuracy

| Dataset | Model | Variant | Class | Test Acc |
|---|---|---|---:|---:|
| PTC_MR | gin | wlcl | 0 | 0.8116 +/- 0.1463 |
| PTC_MR | gin | wlcl | 1 | 0.2441 +/- 0.1562 |

## WL Kernel Label Covariance Matrices

### PTC_MR

- Label distribution: 0:192, 1:152
- Covariance plot: `results/gin_gine_wl/soft_best_h_previous_masks_5fold_50ep_ptc_mr_mask_0_1_3_8_11_12_13_14_16_17/wl_cov_ptc_mr.png`
- Hard-negative thresholds: `[[0.863602876663208, 0.9276573657989502], [0.863602876663208, 0.9276573657989502]]`
- Informativeness metric: `scaler[c,k] = clip((C_k[c,c] - max_{d!=c} C_k[c,d]) / (1 - max_{d!=c} C_k[c,d]), 0, 1)`

#### Soft 1-WL
```text
            0        1
   0    0.745    0.731
   1    0.731    0.720
```

#### Soft 2-WL
```text
            0        1
   0    0.825    0.802
   1    0.802    0.782
```

#### Class/K-WL Scalers

| Class | Soft 1-WL | Soft 2-WL |
|---:|---:|---:|
| 0 | 0.0511 | 0.1175 |
| 1 | 0.0000 | 0.0000 |


## Output Files

- Summary CSV: `results/gin_gine_wl/soft_best_h_previous_masks_5fold_50ep_ptc_mr_mask_0_1_3_8_11_12_13_14_16_17/summary.csv`
- Summary JSON: `results/gin_gine_wl/soft_best_h_previous_masks_5fold_50ep_ptc_mr_mask_0_1_3_8_11_12_13_14_16_17/summary.json`
- Figure-4 PNG: `not generated`
- This report: `results/gin_gine_wl/soft_best_h_previous_masks_5fold_50ep_ptc_mr_mask_0_1_3_8_11_12_13_14_16_17/GIN_GINE_WL_REPORT.md`