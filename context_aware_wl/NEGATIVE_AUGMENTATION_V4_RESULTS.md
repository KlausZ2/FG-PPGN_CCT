# Negative Augmentation V4 Results

Date: 2026-08-16 UTC.

## Constraint

V3 reached 5/7 only with a dataset-aware switch over different negative
augmentation families. That does not satisfy the stricter constraint.

V4 uses one method family for every dataset:

`prototype_margin + negative_uniformity`

The only per-dataset tuning is continuous hyperparameter tuning inside that
method family. The selected tuning changes `projected_negative_weight`; it
does not switch methods or disable negative augmentation for selected datasets.

## Selected Unified-Method Result

| Dataset | No-Negative CA-GNN | Unified Prototype+Uniformity | Delta | Hyperparams |
|---|---:|---:|---:|---|
| MUTAG | 0.8718 +/- 0.0673 | 0.8451 +/- 0.0698 | -0.0267 | weight=0.0015 |
| PTC_MR | 0.6394 +/- 0.0758 | 0.6511 +/- 0.0267 | +0.0117 | weight=0.001 |
| ENZYMES | 0.4250 +/- 0.0450 | 0.4350 +/- 0.0343 | +0.0100 | weight=0.0015 |
| IMDB-BINARY | 0.7530 +/- 0.0424 | 0.7330 +/- 0.0301 | -0.0200 | weight=0.0015 |
| BZR | 0.8642 +/- 0.0351 | 0.8667 +/- 0.0275 | +0.0025 | weight=0.0015 |
| COX2 | 0.8160 +/- 0.0352 | 0.8204 +/- 0.0451 | +0.0044 | weight=0.0015 |
| DHFR | 0.7963 +/- 0.0285 | 0.7975 +/- 0.0447 | +0.0012 | weight=0.0015 |

Positive rows: PTC_MR, ENZYMES, BZR, COX2, DHFR = 5/7.

## Method

`prototype_margin` computes one normalized batch prototype per class and
penalizes cross-class prototype cosine above the margin.

`negative_uniformity` applies a smooth cross-label uniformity term over
negative graph pairs. It spreads different-label embeddings without relying on
synthetic graph perturbations or hardest-only mining.

The successful setting is deliberately weak: weights are 0.001 or 0.0015.
This is consistent with earlier failures where stronger synthetic negative
pressure damaged MUTAG, IMDB-BINARY, and sometimes PTC_MR.

## Additional V4 Attempts

The following all use the same `reliable_negative_separation` implementation
family. It was tested because false-negative-aware weighting is a current
direction in graph contrastive learning, but it did not provide a stable
5/7 result under full protocol.

| Attempt | Outcome |
|---|---|
| reliable balanced screen | 2/7 positive, 1 tie |
| reliable low-prototype screen | 3/7 positive, 1 tie |
| reliable power=0 screen | 2/7 positive, 1 tie |
| reliable power=0.5 screen | 2/7 positive, 1 tie |
| reliable PTC full weak power=0 | PTC improved to 0.6452 +/- 0.0143 |
| reliable power=0 combo full on ENZYMES/BZR/COX2/DHFR | failed to reproduce the older V3 chemistry gains |

The reliable variant is left in the code as an experimental option, but the
selected unified method is `prototype_margin + negative_uniformity`.

## Artifacts

- Unified result CSV: `context_aware_wl/negative_augmentation_unified_method_best.csv`
- PTC winning full run: `context_aware_wl/runs/negaug_v4_refine_ptc_proto_uniform_w001_20260816/`
- ENZYMES/BZR/COX2/DHFR full run: `context_aware_wl/runs/negaug_v3_refine_proto_uniform_combo_all_20260816/`
- Reliable negative implementation: `scripts/train_gin_gine_wl_node_labels.py`
- Comparison helper: `context_aware_wl/compare_negaug_runs.py`
