# Projected Negative Generation on Best Context-Aware GNNs

Date: 2026-08-09

This is the corrected experiment. The earlier run fixed the backbone to GIN, which is not the right protocol for the question. Here each dataset uses its previously best context-aware GNN configuration from `context_aware_wl/gnn_context_aware_best.csv`, then adds the new hard-negative generation schemes on top of that exact context-aware GNN.

## Implementation

- `projected_hard_noise`: the proposed candidate-filtered hard negative formulation. For a target graph, the local perturbation radius is `beta * min_cross_distance`; the candidate is projected into that ball and kept only if it becomes harder for the anchor and remains semantically closer to the target class than to the other class.
- `filtered_random_noise`: revised scheme 1. It uses all different-label pairs as candidate sources, but applies the same local-radius, hardness, and semantic-consistency filters. This keeps the broad random-pair coverage while removing invalid synthetic negatives.
- `dimdrop_projected_noise`: revised scheme 3. It first selects important dimensions using the drop-one-dimension supervised-contrastive proxy, then generates/project-filters perturbations only in that selected dimension subspace.
- Code anchors:
  - `scripts/train_gin_gine_wl_node_labels.py`: `WLContrastiveLoss`, `_projected_filtered_noise_loss`, `_dimension_drop_mask`
  - `context_aware_wl/run_context_aware_gnn_search.py`: `--use-best-gnn-configs`, per-dataset best-backbone plumbing
  - `tests/test_projected_hard_noise.py`: unit tests for projected hard, filtered random, and dimdrop-projected losses

## Corrected Protocol

The run now uses one best context-aware GNN per dataset, not a universal GIN backbone.

| Dataset | Context GNN used | Context config |
|---|---|---|
| MUTAG | DGCNN `ca_sep`, hidden 64, 3 layers, dropout 0.5 | `ca_random_graph`, h=(3,1), mask=[0,2,3] |
| PTC_MR | DGCNN `ca_sep`, hidden 128, 3 layers, dropout 0.3 | `ca_random_graph`, h=(6,3), mask=[1,2,6,16] |
| ENZYMES | DGCNN `ca_learned`, hidden 128, 4 layers, dropout 0.3 | `ca_cooccur_graph`, h=(3,1), no mask |
| IMDB-BINARY | GCN `ca_learned`, hidden 128, 4 layers, dropout 0.3 | `ca_cooccur_graph`, h=(2,1), no mask |
| BZR | GINE `ca_sep`, hidden 128, 4 layers, dropout 0.3 | `ca_random_graph`, h=(4,3), mask=[23] |
| COX2 | GCN `ca_learned`, hidden 128, 4 layers, dropout 0.3 | `ca_cooccur_graph`, h=(3,1), no mask |
| DHFR | GIN `ca_sep`, hidden 128, 4 layers, dropout 0.3 | `ca_cooccur_graph`, h=(7,1), mask=[12,13,16,28,41,47,52] |

Shared training protocol:

- 50 epochs, 5-fold nested CV, seed 20260712
- one best context config, one best fusion, one best backbone per dataset
- projection dimension 64, batch size 128
- candidate projection parameters: `alpha=0.05`, `beta=0.25`, semantic margin `0.0`

Runs:

- `context_aware_wl/runs/negaug_bestctx_projected_hard_20260809/`
- `context_aware_wl/runs/negaug_bestctx_filtered_random_20260809/`
- `context_aware_wl/runs/negaug_bestctx_dimdrop_projected_20260809/`

All three runs completed without worker failures.

## Results

The `Original best` column is the previous best context-aware GNN result from `context_aware_wl/gnn_context_aware_best.csv`, under the same 50-epoch/5-fold nested-CV family of experiments.

| Dataset | Best context GNN | Original best | Projected hard | Δ | Filtered random | Δ | Dimdrop-proj | Δ | Best new |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| MUTAG | DGCNN `ca_sep` | 0.8718 +/- 0.0673 | 0.8505 +/- 0.0782 | -0.0213 | 0.8612 +/- 0.0737 | -0.0107 | 0.8398 +/- 0.0733 | -0.0320 | filtered_random 0.8612 |
| PTC_MR | DGCNN `ca_sep` | 0.6394 +/- 0.0758 | 0.6219 +/- 0.0440 | -0.0175 | 0.6048 +/- 0.0313 | -0.0346 | 0.6133 +/- 0.0229 | -0.0261 | projected_hard 0.6219 |
| ENZYMES | DGCNN `ca_learned` | 0.4250 +/- 0.0450 | 0.4183 +/- 0.0509 | -0.0067 | 0.4133 +/- 0.0360 | -0.0117 | 0.4067 +/- 0.0170 | -0.0183 | projected_hard 0.4183 |
| IMDB-BINARY | GCN `ca_learned` | 0.7530 +/- 0.0424 | 0.7220 +/- 0.0387 | -0.0310 | 0.7150 +/- 0.0466 | -0.0380 | 0.7110 +/- 0.0368 | -0.0420 | projected_hard 0.7220 |
| BZR | GINE `ca_sep` | 0.8642 +/- 0.0351 | 0.8394 +/- 0.0216 | -0.0248 | 0.8345 +/- 0.0171 | -0.0296 | 0.8493 +/- 0.0348 | -0.0148 | dimdrop_projected 0.8493 |
| COX2 | GCN `ca_learned` | 0.8160 +/- 0.0352 | 0.7946 +/- 0.0431 | -0.0214 | 0.8032 +/- 0.0437 | -0.0128 | 0.7882 +/- 0.0545 | -0.0278 | filtered_random 0.8032 |
| DHFR | GIN `ca_sep` | 0.7963 +/- 0.0285 | 0.7725 +/- 0.0485 | -0.0238 | 0.7817 +/- 0.0357 | -0.0145 | 0.7751 +/- 0.0446 | -0.0211 | filtered_random 0.7817 |

## Interpretation

- None of the three new negative-generation schemes improves over the original best context-aware GNN on this corrected protocol.
- The new formulation is implemented and trainable, but as a direct add-on it behaves like extra regularization that is usually too strong for the already tuned best GNNs.
- `filtered_random_noise` is the least harmful on MUTAG, COX2, and DHFR, and is the best of the three on those datasets.
- `projected_hard_noise` is the best of the three on PTC_MR, ENZYMES, and IMDB-BINARY, but still below the original best GNN.
- `dimdrop_projected_noise` is only the best new scheme on BZR. It helps preserve some dimension-level structure, but does not recover the original GINE `ca_sep` result.
- The previous GIN-only experiment should not be used as the answer to “does this help the original context-aware GNN?” It tested a different backbone protocol and is only useful as an implementation smoke test.

## Recommended Next Step

Do not claim this negative-generation version improves the context-aware GNN. If we still want to pursue it, the next experiment should weaken or schedule the auxiliary loss rather than attach it at a fixed global strength:

- anneal negative-generation weight from 0 to a small value after classifier/context loss stabilizes;
- tune `alpha`, `beta`, and scheme weight per dataset instead of using one global setting;
- log candidate accept rates during training and stop applying the auxiliary loss when acceptance collapses;
- try the projected filter only on the hardest folds/datasets instead of every batch.

## Verification

- Unit tests: `.venv/bin/python -m pytest tests/test_projected_hard_noise.py -q` → 4 passed.
- Runner help exposes the corrected protocol flags: `--use-best-gnn-configs` and `--best-gnn-config-csv`.

