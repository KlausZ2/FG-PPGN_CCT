# GIN/GINE WL-Contrastive Programming Log

## What Was Added

- Added `scripts/train_gin_gine_wl.py`.
- The script uses PyTorch Geometric `GINConv` and `GINEConv` as the local GIN/GINE implementations.
- It supports three experiment variants:
  - `baseline`: original supervised GIN/GINE with cross-entropy only.
  - `wlcl`: shared encoder plus classifier head and projection head, trained with CE plus WL-guided contrastive loss.
  - `both`: runs baseline and WLCL on the same selected graphs and splits.
- It saves `summary.csv`, `summary.json`, `GIN_GINE_WL_REPORT.md`, and WL kernel caches under `results/gin_gine_wl/<run-name>/`.

## Formula Choices I Filled In

The requested Figure 3 structure is implemented as:

```text
G -> GIN/GINE encoder -> h_G
h_G -> classifier head -> y_hat
h_G -> projection head -> z_G
```

For each dataset, class `c`, and WL order `k in {1,2,3}`, the WL informativeness score is:

```text
s_{c,k} = max(0, mean K_k(i,j | y_i=y_j=c, i!=j) - mean K_k(i,j | y_i=c, y_j!=c))
```

The per-class WL weight used in the contrastive loss is:

```text
alpha_{c,k} = (s_{c,k} + eps_wl) / sum_l (s_{c,l} + eps_wl)
```

For anchor graph `i`, the WL-weighted target similarity to graph `j` is:

```text
W_{i,j} = sum_k alpha_{y_i,k} K_k(i,j)
```

Same-label positive probabilities in a batch are:

```text
q_{i,j} = exp(W_{i,j} / tau_wl) / sum_{p: y_p=y_i, p!=i} exp(W_{i,p} / tau_wl)
```

The WL-guided contrastive term is:

```text
L_wl-pos = - mean_i sum_j q_{i,j} log softmax((z_i dot z_j) / tau)_j
```

Hard negatives are different-label pairs with large WL similarity. The hard threshold is the configured quantile of different-label `W_{i,j}` values over the selected dataset:

```text
r_{i,j} = clip((W_{i,j} - q_hard) / (1 - q_hard), 0, 1)
```

These pairs receive two pushes:

```text
logit_{i,j} += beta_hard r_{i,j}
L_hard = mean_{hard i,j} r_{i,j} max(0, cos(z_i,z_j) - m)^2
```

The total training loss is:

```text
L_total = CE(y_hat, y) + lambda_contrastive * (L_wl-pos + lambda_hard * L_hard)
```

During inference, only the classifier head is used.

## Practical Assumptions

- Exact 3-WL is expensive on large graphs, so when `--wl-orders` includes `3` and `--max-nodes` is not provided, the script automatically applies `--max-3wl-nodes` to the selected experiment subset.
- For datasets with no node features, node degree one-hot features are created with `--degree-cap`.
- `--models auto` uses GINE when TU edge features exist, otherwise GIN. Explicit `--models both` also runs GINE on no-edge-feature datasets using a constant edge feature.
- The current local PyTorch install is CPU-only, so quick verification runs should use small `--epochs`, `--max-graphs`, and bounded `--max-nodes`.

## Example Commands

Baseline quick run:

```powershell
.venv\Scripts\python.exe scripts\train_gin_gine_wl.py --mode baseline --datasets MUTAG PTC_MR PROTEINS NCI1 COLLAB IMDB-BINARY IMDB-MULTI REDDIT-BINARY REDDIT-MULTI-5K --epochs 3 --splits 1 --max-graphs 120 --batch-size 32 --run-name baseline_quick
```

WLCL bounded exact 1/2/3-WL run:

```powershell
.venv\Scripts\python.exe scripts\train_gin_gine_wl.py --mode both --datasets MUTAG PTC_MR IMDB-BINARY IMDB-MULTI --epochs 5 --splits 1 --max-graphs 36 --max-nodes 18 --batch-size 16 --run-name wlcl_3wl_quick
```

## Runs Completed In This Workspace

Environment check:

```text
Python 3.13.5
torch 2.12.0+cpu
torch_geometric 2.8.0
numpy 2.4.6
scipy 1.17.1
sklearn not installed
```

Syntax check:

```powershell
.venv\Scripts\python.exe -m py_compile scripts\train_gin_gine_wl.py
```

Smoke run:

```powershell
.venv\Scripts\python.exe scripts\train_gin_gine_wl.py --mode both --datasets MUTAG --epochs 1 --splits 1 --max-graphs 12 --max-nodes 18 --batch-size 8 --run-name smoke_mutag --models auto
```

Saved:

```text
results/gin_gine_wl/smoke_mutag/summary.csv
results/gin_gine_wl/smoke_mutag/summary.json
results/gin_gine_wl/smoke_mutag/GIN_GINE_WL_REPORT.md
```

Baseline quick run across the requested TU datasets:

```powershell
.venv\Scripts\python.exe scripts\train_gin_gine_wl.py --mode baseline --datasets MUTAG PTC_MR PROTEINS NCI1 COLLAB IMDB-BINARY IMDB-MULTI REDDIT-BINARY REDDIT-MULTI-5K --epochs 3 --splits 1 --max-graphs 120 --batch-size 32 --run-name baseline_quick --models auto
```

Saved:

```text
results/gin_gine_wl/baseline_quick/summary.csv
results/gin_gine_wl/baseline_quick/summary.json
results/gin_gine_wl/baseline_quick/GIN_GINE_WL_REPORT.md
```

Exact 1/2/3-WL WLCL quick run on bounded small-graph subsets:

```powershell
.venv\Scripts\python.exe scripts\train_gin_gine_wl.py --mode both --datasets MUTAG PTC_MR IMDB-BINARY IMDB-MULTI --epochs 3 --splits 1 --max-graphs 36 --max-nodes 18 --batch-size 16 --run-name wlcl_3wl_quick --models auto
```

Saved:

```text
results/gin_gine_wl/wlcl_3wl_quick/summary.csv
results/gin_gine_wl/wlcl_3wl_quick/summary.json
results/gin_gine_wl/wlcl_3wl_quick/GIN_GINE_WL_REPORT.md
results/gin_gine_wl/wlcl_3wl_quick/wl_mutag.npz
results/gin_gine_wl/wlcl_3wl_quick/wl_ptc_mr.npz
results/gin_gine_wl/wlcl_3wl_quick/wl_imdb_binary.npz
results/gin_gine_wl/wlcl_3wl_quick/wl_imdb_multi.npz
```

Baseline quick performance:

| Dataset | Model | Test Acc |
|---|---|---:|
| MUTAG | GINE | 0.5000 |
| PTC_MR | GINE | 0.5000 |
| PROTEINS | GIN | 0.4167 |
| NCI1 | GIN | 0.5000 |
| COLLAB | GIN | 0.5833 |
| IMDB-BINARY | GIN | 0.5833 |
| IMDB-MULTI | GIN | 0.3333 |
| REDDIT-BINARY | GIN | 0.6667 |
| REDDIT-MULTI-5K | GIN | 0.1000 |

WLCL quick performance:

| Dataset | Model | Baseline Test Acc | WLCL Test Acc |
|---|---|---:|---:|
| MUTAG | GINE | 0.5000 | 0.5000 |
| PTC_MR | GINE | 0.5000 | 0.5000 |
| IMDB-BINARY | GIN | 0.2500 | 0.5000 |
| IMDB-MULTI | GIN | 0.3333 | 0.3333 |

## Literature Sanity Check Added After Review

The quick-run numbers above are not comparable to published benchmark tables. They are smoke/debug results only.

Main reasons:

- The quick run used `3 epochs`, `1 split`, and at most `120` selected graphs per dataset.
- With the default 80/10/10 split, binary datasets with 120 selected graphs have only 12 test graphs, so accuracies move in steps of `1/12 = 0.0833`. That is why values such as `0.5000`, `0.5833`, and `0.6667` look artificially neat.
- The GIN paper reports 10-fold cross-validation results, tunes hyperparameters, and selects the best epoch across folds.
- The GIN paper uses 5 GNN layers including the input layer, 2-layer MLPs, batch normalization, Adam with initial learning rate 0.01 and learning-rate decay.
- The GIN paper uses feature handling that differs from this quick script: REDDIT node features are all set to the same constant in the paper, while this quick script currently uses degree one-hot for all featureless datasets.
- The quick script's `--models auto` uses GINE for datasets with edge features such as MUTAG/PTC_MR. Published GIN tables report GIN/SUM-MLP, not GINE.

Approximate published GIN-0 / SUM-MLP test accuracies from Xu et al., "How Powerful are Graph Neural Networks?" ICLR 2019:

| Dataset | Published GIN-0 Test Acc |
|---|---:|
| MUTAG | 89.4 +/- 5.6 |
| PTC | 64.6 +/- 7.0 |
| PROTEINS | 76.2 +/- 2.8 |
| NCI1 | 82.7 +/- 1.7 |
| COLLAB | 80.2 +/- 1.9 |
| IMDB-BINARY | 75.1 +/- 5.1 |
| IMDB-MULTI | 52.3 +/- 2.8 |
| REDDIT-BINARY | 92.4 +/- 2.5 |
| REDDIT-MULTI-5K | 57.5 +/- 1.5 |

Conclusion: the current quick results do not validate performance. They only validate that the baseline and WLCL training code runs end-to-end and writes artifacts. A fair comparison needs the published protocol or a close approximation: full datasets, 10-fold CV, more epochs, correct dataset-specific feature handling, and multiple seeds/folds.

## Full Small-Dataset Literature Check

After the quick-run sanity check, the script was updated with:

- `--cv-folds` for stratified k-fold CV.
- `--cv-protocol paper`, where each fold trains on 9/10 of the data and reports held-out fold accuracy, closer to the GIN paper's table protocol.
- `--feature-policy gin-paper`, where REDDIT uses constant node features, IMDB/COLLAB use degree one-hot, and bioinformatics datasets use provided node features.
- `--pooling auto`, where bioinformatics datasets use sum pooling and social datasets use mean pooling.
- Learning-rate decay via `--lr-decay-step` and `--lr-decay-gamma`.
- Fold-level progress logging and partial summary files for long runs.

The two smallest datasets were rerun fully, without graph subsampling:

```powershell
.venv\Scripts\python.exe scripts\train_gin_gine_wl.py --mode baseline --datasets MUTAG PTC_MR --epochs 100 --cv-folds 10 --cv-protocol paper --batch-size 128 --num-layers 5 --hidden-dim 32 --dropout 0.5 --lr 0.01 --lr-decay-step 50 --lr-decay-gamma 0.5 --models gin --feature-policy gin-paper --pooling auto --run-name full_gin_small2_paper10fold_100ep
```

Saved:

```text
results/gin_gine_wl/full_gin_small2_paper10fold_100ep/summary.csv
results/gin_gine_wl/full_gin_small2_paper10fold_100ep/summary.json
results/gin_gine_wl/full_gin_small2_paper10fold_100ep/GIN_GINE_WL_REPORT.md
```

Comparison to Xu et al. GIN-0 / SUM-MLP:

| Dataset | Full Local GIN Baseline | Published GIN-0 |
|---|---:|---:|
| MUTAG | 87.87 +/- 8.11 | 89.4 +/- 5.6 |
| PTC_MR | 61.83 +/- 5.13 | 64.6 +/- 7.0 |

This is now in the right range for a local PyG implementation, though still not an exact reproduction because it does not run the original authors' full hyperparameter selection grid.

## WLCL Integration Audit And Full Small-Dataset Run

Integration checks performed:

- `py_compile` passed for `scripts/train_gin_gine_wl.py`.
- Checked `WLContrastiveLoss` tensor flow:
  - `matrix_id` indexes the selected-dataset WL kernel rows/columns.
  - `class_weights[y_i, k]` selects class-specific WL-order weights for each anchor.
  - `W_ij = sum_k alpha_{y_i,k} K_k(i,j)` is computed by `torch.einsum("bo,obp->bp", ...)`.
  - positives are same-label non-self pairs.
  - hard negatives are different-label pairs above the dataset hard threshold.
  - hard-negative logits are boosted in the InfoNCE denominator, and the margin term pushes their cosine similarity down.
- Ran a synthetic forward/backward check:
  - loss finite.
  - hard-negative mask non-empty.
  - gradient reached the normalized projection input.

No integration error was found in this audit. This is a code-level/runtime check, not a proof that the loss design is optimal.

Because the two-dataset run exceeded two minutes, exact 3-WL was skipped as requested. The run used full MUTAG and PTC_MR with `1-WL + 2-WL` only:

```powershell
.venv\Scripts\python.exe scripts\train_gin_gine_wl.py --mode wlcl --datasets MUTAG PTC_MR --epochs 100 --cv-folds 10 --cv-protocol paper --batch-size 128 --num-layers 5 --hidden-dim 32 --dropout 0.5 --lr 0.01 --lr-decay-step 50 --lr-decay-gamma 0.5 --models gin --feature-policy gin-paper --pooling auto --wl-orders 1 2 --contrastive-weight 0.1 --run-name full_gin_small2_wlcl_12wl_paper10fold_100ep
```

Saved:

```text
results/gin_gine_wl/full_gin_small2_wlcl_12wl_paper10fold_100ep/summary.csv
results/gin_gine_wl/full_gin_small2_wlcl_12wl_paper10fold_100ep/summary.json
results/gin_gine_wl/full_gin_small2_wlcl_12wl_paper10fold_100ep/GIN_GINE_WL_REPORT.md
results/gin_gine_wl/full_gin_small2_wlcl_12wl_paper10fold_100ep/wl_mutag.npz
results/gin_gine_wl/full_gin_small2_wlcl_12wl_paper10fold_100ep/wl_ptc_mr.npz
```

Comparison against the prior full GIN baseline:

| Dataset | GIN Baseline | GIN + WLCL (1/2-WL) | Delta |
|---|---:|---:|---:|
| MUTAG | 87.87 +/- 8.11 | 89.45 +/- 6.66 | +1.58 |
| PTC_MR | 61.83 +/- 5.13 | 64.46 +/- 4.56 | +2.63 |

WL diagnostics:

| Dataset | Hard Threshold | Class 0 Weights (1-WL, 2-WL) | Class 1 Weights (1-WL, 2-WL) |
|---|---:|---:|---:|
| MUTAG | 0.9356 | 0.4222, 0.5778 | 0.5933, 0.4067 |
| PTC_MR | 0.9079 | 0.5028, 0.4972 | 0.5000, 0.5000 |

## Full Small-Dataset Run With 3-WL(h=0), Covariance, And Per-Class Deltas

Requested follow-up: rerun MUTAG and PTC_MR with 3-WL included, report model performance, standalone k-WL/label covariance matrices, and per-class performance gains/drops.

Implementation updates:

- Added WL covariance matrices to each `wl_*.json` metadata file and to the Markdown report.
- Added per-class test accuracy mean/std to `summary.csv`, `summary.json`, and the Markdown report.
- Added per-class delta-vs-baseline table when `--mode both` is used.
- Added a fast `3-WL(h=0)` initial ordered-triple histogram path to avoid materializing all triples.
- Fixed an auto-cap bug: the script previously applied `max_nodes=18` whenever WL order 3 was requested. It now applies that cap only for refined exact 3-WL with `h3>0`. The final run below is full-data.

Important note: this run uses `3-WL(h=0)`, not refined `3-WL(h=1)`. Full refined 3-WL on PTC_MR would be extremely slow in the current pure-Python implementation.

Command:

```powershell
.venv\Scripts\python.exe scripts\train_gin_gine_wl.py --mode both --datasets MUTAG PTC_MR --epochs 100 --cv-folds 10 --cv-protocol paper --batch-size 128 --num-layers 5 --hidden-dim 32 --dropout 0.5 --lr 0.01 --lr-decay-step 50 --lr-decay-gamma 0.5 --models gin --feature-policy gin-paper --pooling auto --wl-orders 1 2 3 --h3 0 --contrastive-weight 0.1 --run-name full_gin_small2_wlcl_123wl_h0_full_paper10fold_100ep
```

Saved:

```text
results/gin_gine_wl/full_gin_small2_wlcl_123wl_h0_full_paper10fold_100ep/summary.csv
results/gin_gine_wl/full_gin_small2_wlcl_123wl_h0_full_paper10fold_100ep/summary.json
results/gin_gine_wl/full_gin_small2_wlcl_123wl_h0_full_paper10fold_100ep/GIN_GINE_WL_REPORT.md
results/gin_gine_wl/full_gin_small2_wlcl_123wl_h0_full_paper10fold_100ep/wl_mutag.npz
results/gin_gine_wl/full_gin_small2_wlcl_123wl_h0_full_paper10fold_100ep/wl_ptc_mr.npz
```

Overall performance:

| Dataset | Baseline | GIN + WLCL 1/2/3-WL(h=0) | Delta |
|---|---:|---:|---:|
| MUTAG | 87.87 +/- 8.11 | 90.45 +/- 6.80 | +2.58 |
| PTC_MR | 61.83 +/- 5.13 | 62.78 +/- 4.52 | +0.95 |

Per-class deltas:

| Dataset | Class | Baseline | WLCL | Delta |
|---|---:|---:|---:|---:|
| MUTAG | 0 | 95.24 | 95.24 | +0.00 |
| MUTAG | 1 | 84.10 | 87.95 | +3.85 |
| PTC_MR | 0 | 89.55 | 96.34 | +6.79 |
| PTC_MR | 1 | 26.79 | 20.38 | -6.42 |

WL class weights:

| Dataset | Class | 1-WL | 2-WL | 3-WL(h=0) |
|---|---:|---:|---:|---:|
| MUTAG | 0 | 0.2804 | 0.3838 | 0.3357 |
| MUTAG | 1 | 0.3822 | 0.2620 | 0.3558 |
| PTC_MR | 0 | 0.3060 | 0.3025 | 0.3915 |
| PTC_MR | 1 | 0.3333 | 0.3333 | 0.3333 |

## WLCL Scaler Update: No WL Effect When A Class Has No Informative WL

Issue identified: the previous WLCL implementation added a small floor and normalized WL weights across orders. This meant that if all WL kernels were uninformative for a class, that class still received a uniform WLCL signal.

New metric based only on the WL-label covariance matrix:

```text
C_k[a,b] = mean K_k(i,j | y_i=a, y_j=b)
b* = argmax_{b != c} C_k[c,b]
scaler_{c,k} = clip((C_k[c,c] - C_k[c,b*]) / (1 - C_k[c,b*]), 0, 1)
```

Interpretation:

- `C_k[c,c]` is same-label structural similarity for class `c`.
- `C_k[c,b*]` is the most confusing other-label structural similarity.
- The numerator is the positive separation margin.
- The denominator normalizes by the remaining possible gap to perfect same-class similarity.
- If a WL order is not more self-similar than the hardest other class, its scaler is `0`.
- If all scalers for a class are `0`, that class contributes no WLCL loss and is trained only by cross-entropy.

The loss is now:

```text
L_WLCL = sum_{i,k} scaler_{y_i,k} L_{i,k} / sum_{i,k} scaler_{y_i,k}
```

Hard-negative thresholds are also per class and per WL order:

```text
q_hard[c,k] = quantile_0.9 { K_k(i,j) | y_i=c, y_j != c }
```

Full rerun with the new scaler:

```powershell
.venv\Scripts\python.exe scripts\train_gin_gine_wl.py --mode both --datasets MUTAG PTC_MR --epochs 100 --cv-folds 10 --cv-protocol paper --batch-size 128 --num-layers 5 --hidden-dim 32 --dropout 0.5 --lr 0.01 --lr-decay-step 50 --lr-decay-gamma 0.5 --models gin --feature-policy gin-paper --pooling auto --wl-orders 1 2 3 --h3 0 --contrastive-weight 0.1 --run-name full_gin_small2_wlcl_scaler_123wl_h0_full_paper10fold_100ep
```

Saved:

```text
results/gin_gine_wl/full_gin_small2_wlcl_scaler_123wl_h0_full_paper10fold_100ep/summary.csv
results/gin_gine_wl/full_gin_small2_wlcl_scaler_123wl_h0_full_paper10fold_100ep/summary.json
results/gin_gine_wl/full_gin_small2_wlcl_scaler_123wl_h0_full_paper10fold_100ep/GIN_GINE_WL_REPORT.md
```

Overall performance:

| Dataset | Baseline | Scaler-WLCL 1/2/3-WL(h=0) | Delta |
|---|---:|---:|---:|
| MUTAG | 87.87 +/- 8.11 | 91.51 +/- 7.57 | +3.64 |
| PTC_MR | 61.83 +/- 5.13 | 64.25 +/- 4.02 | +2.42 |

Per-class deltas:

| Dataset | Class | Baseline | Scaler-WLCL | Delta |
|---|---:|---:|---:|---:|
| MUTAG | 0 | 95.24 | 85.95 | -9.29 |
| MUTAG | 1 | 84.10 | 94.36 | +10.26 |
| PTC_MR | 0 | 89.55 | 94.21 | +4.66 |
| PTC_MR | 1 | 26.79 | 26.42 | -0.38 |

Class/k-WL scalers:

| Dataset | Class | 1-WL | 2-WL | 3-WL(h=0) |
|---|---:|---:|---:|---:|
| MUTAG | 0 | 0.0630 | 0.1546 | 0.4576 |
| MUTAG | 1 | 0.1948 | 0.0572 | 0.6852 |
| PTC_MR | 0 | 0.1331 | 0.1540 | 0.2318 |
| PTC_MR | 1 | 0.0000 | 0.0000 | 0.0000 |

## Full h=3 Run For 1-WL, 2-WL, And 3-WL

Follow-up run with all WL orders using three refinement iterations:

```powershell
.venv\Scripts\python.exe scripts\train_gin_gine_wl.py --mode both --datasets MUTAG PTC_MR --epochs 100 --cv-folds 10 --cv-protocol paper --batch-size 128 --num-layers 5 --hidden-dim 32 --dropout 0.5 --lr 0.01 --lr-decay-step 50 --lr-decay-gamma 0.5 --models gin --feature-policy gin-paper --pooling auto --wl-orders 1 2 3 --h1 3 --h2 3 --h3 3 --max-3wl-nodes 1000 --contrastive-weight 0.1 --run-name full_gin_small2_wlcl_scaler_123wl_h333_full_paper10fold_100ep
```

Saved:

```text
results/gin_gine_wl/full_gin_small2_wlcl_scaler_123wl_h333_full_paper10fold_100ep/summary.csv
results/gin_gine_wl/full_gin_small2_wlcl_scaler_123wl_h333_full_paper10fold_100ep/summary.json
results/gin_gine_wl/full_gin_small2_wlcl_scaler_123wl_h333_full_paper10fold_100ep/GIN_GINE_WL_REPORT.md
results/gin_gine_wl/full_gin_small2_wlcl_scaler_123wl_h333_full_paper10fold_100ep/wl_mutag.npz
results/gin_gine_wl/full_gin_small2_wlcl_scaler_123wl_h333_full_paper10fold_100ep/wl_ptc_mr.npz
```

Overall performance:

| Dataset | Baseline | Scaler-WLCL 1/2/3-WL h=3 | Delta |
|---|---:|---:|---:|
| MUTAG | 87.87 +/- 8.11 | 91.53 +/- 6.08 | +3.66 |
| PTC_MR | 61.83 +/- 5.13 | 66.50 +/- 6.67 | +4.67 |

Per-class deltas:

| Dataset | Class | Baseline | Scaler-WLCL | Delta |
|---|---:|---:|---:|---:|
| MUTAG | 0 | 95.24 | 90.71 | -4.52 |
| MUTAG | 1 | 84.10 | 91.92 | +7.82 |
| PTC_MR | 0 | 89.55 | 96.34 | +6.79 |
| PTC_MR | 1 | 26.79 | 28.79 | +2.00 |

Class/k-WL scalers:

| Dataset | Class | 1-WL | 2-WL | 3-WL |
|---|---:|---:|---:|---:|
| MUTAG | 0 | 0.0630 | 0.0812 | 0.1643 |
| MUTAG | 1 | 0.1948 | 0.0989 | 0.3948 |
| PTC_MR | 0 | 0.1331 | 0.1743 | 0.2307 |
| PTC_MR | 1 | 0.0000 | 0.0000 | 0.0000 |

## Multi-Dataset Auto GIN/GINE Run With Covariance PNGs

Follow-up request: run the same scaler-WLCL method across the GIN/GINE dataset list and generate a WL covariance matrix image for each completed dataset.

Implementation updates:

- Added `plot_wl_covariances(...)`, which saves one PNG per dataset with side-by-side 1-WL/2-WL/3-WL covariance heatmaps.
- Added `--max-3wl-work` to prevent exact full 3-WL h=3 jobs from silently running into impractical multi-day/memory-scale computations.
- Removed silent node-count truncation for 3-WL; datasets are either run on the selected full data or explicitly skipped with the reason.

Command:

```powershell
.venv\Scripts\python.exe scripts\train_gin_gine_wl.py --mode both --datasets MUTAG PTC_MR PROTEINS NCI1 COLLAB IMDB-BINARY IMDB-MULTI REDDIT-BINARY REDDIT-MULTI-5K --epochs 100 --cv-folds 10 --cv-protocol paper --batch-size 128 --num-layers 5 --hidden-dim 32 --dropout 0.5 --lr 0.01 --lr-decay-step 50 --lr-decay-gamma 0.5 --models auto --feature-policy gin-paper --pooling auto --wl-orders 1 2 3 --h1 3 --h2 3 --h3 3 --max-3wl-nodes 10000 --max-3wl-work 1000000000 --contrastive-weight 0.1 --run-name all_auto_wlcl_scaler_123wl_h333_work1e9_paper10fold_100ep
```

Saved:

```text
results/gin_gine_wl/all_auto_wlcl_scaler_123wl_h333_work1e9_paper10fold_100ep/summary.csv
results/gin_gine_wl/all_auto_wlcl_scaler_123wl_h333_work1e9_paper10fold_100ep/summary.json
results/gin_gine_wl/all_auto_wlcl_scaler_123wl_h333_work1e9_paper10fold_100ep/GIN_GINE_WL_REPORT.md
```

Completed datasets:

| Dataset | Model | Baseline | Scaler-WLCL | Delta | Covariance PNG |
|---|---|---:|---:|---:|---|
| MUTAG | GINE | 91.51 +/- 4.34 | 90.39 +/- 5.98 | -1.11 | `wl_cov_mutag.png` |
| PTC_MR | GINE | 65.77 +/- 4.55 | 68.02 +/- 3.87 | +2.25 | `wl_cov_ptc_mr.png` |
| IMDB-BINARY | GIN | 78.60 +/- 3.29 | 78.90 +/- 2.98 | +0.30 | `wl_cov_imdb_binary.png` |
| IMDB-MULTI | GIN | 51.20 +/- 2.66 | 52.80 +/- 2.73 | +1.60 | `wl_cov_imdb_multi.png` |

Skipped datasets:

| Dataset | Reason |
|---|---|
| PROTEINS | exact 3-WL h=3 estimated sum(n^4)=345,587,241,289 > 1,000,000,000 |
| NCI1 | exact 3-WL h=3 estimated sum(n^4)=10,546,006,873 > 1,000,000,000 |
| COLLAB | exact 3-WL h=3 estimated sum(n^4)=2,832,577,099,310 > 1,000,000,000 |
| REDDIT-BINARY | exact 3-WL h=3 estimated sum(n^4)=4,672,509,756,078,396 > 1,000,000,000 |
| REDDIT-MULTI-5K | exact 3-WL h=3 estimated sum(n^4)=5,799,162,425,049,551 > 1,000,000,000 |
