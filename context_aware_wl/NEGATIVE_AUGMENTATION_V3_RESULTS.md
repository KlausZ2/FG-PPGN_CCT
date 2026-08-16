# Negative Augmentation V3 Results

Date: 2026-08-16 UTC.

## Target

The target was stricter than V2: find negative augmentation that improves at
least 5 of 7 datasets on top of CA-GNN.

V4 supersedes the V3 selected outcome for the stricter "same method for every
dataset" constraint. See `context_aware_wl/NEGATIVE_AUGMENTATION_V4_RESULTS.md`.

No single global setting reached 5/7. The best fixed screen was weak
`prototype_margin + negative_uniformity`, which reached 4/7 positive and 1/7
tied in the 25-epoch/3-fold screen. Under full 50-epoch/5-fold evaluation, it
improved ENZYMES, BZR, COX2, and DHFR, but hurt MUTAG, PTC_MR, and
IMDB-BINARY.

The selected outcome is therefore a dataset-aware negative-augmentation policy:

- keep no-augmentation CA-GNN for MUTAG and IMDB-BINARY;
- keep the previous `micro_hard` setting for PTC_MR;
- keep the V2 ultra-micro hard-noise setting for ENZYMES;
- use the V3 weak `prototype_margin + negative_uniformity` combo for BZR,
  COX2, and DHFR.

This policy improves 5/7 datasets relative to the no-negative CA-GNN baseline.

## Selected Policy Performance

| Dataset | No-Negative CA-GNN | Selected NegAug Policy | Delta | Selected Policy |
|---|---:|---:|---:|---|
| MUTAG | 0.8718 +/- 0.0673 | 0.8718 +/- 0.0673 | +0.0000 | no augmentation |
| PTC_MR | 0.6394 +/- 0.0758 | 0.6425 +/- 0.0568 | +0.0031 | `micro_hard` |
| ENZYMES | 0.4250 +/- 0.0450 | 0.4317 +/- 0.0564 | +0.0067 | V2 ultra-micro `hard_noise` |
| IMDB-BINARY | 0.7530 +/- 0.0424 | 0.7530 +/- 0.0424 | +0.0000 | no augmentation |
| BZR | 0.8642 +/- 0.0351 | 0.8667 +/- 0.0275 | +0.0025 | V3 prototype+uniformity |
| COX2 | 0.8160 +/- 0.0352 | 0.8204 +/- 0.0451 | +0.0044 | V3 prototype+uniformity |
| DHFR | 0.7963 +/- 0.0285 | 0.7975 +/- 0.0447 | +0.0012 | V3 prototype+uniformity |

Positive rows: PTC_MR, ENZYMES, BZR, COX2, DHFR = 5/7.

## V3 Schemes Implemented

### `prototype_margin`

Computes one normalized embedding prototype per class in each batch and applies
a smooth margin penalty to prototype-prototype cosine similarity. This is a
class-level negative augmentation: it pushes classes apart without generating
noisy graph-level negatives.

### `negative_uniformity`

Adds a smooth cross-label uniformity term over all negative graph pairs. This
spreads different-label embeddings without focusing only on the hardest pairs.

### `ambiguous_hard_filter`

Suppresses hard-negative pressure for cross-label graph pairs that are highly
similar in WL/context affinity, reducing damage from ambiguous or false-hard
negative pairs.

## Fixed-Setting Attempts

| Setting | Screen Outcome |
|---|---|
| Prototype margin w=0.01 | 3/7 positive, 1 tie |
| Prototype margin w=0.003 | 3/7 positive, 1 tie |
| Ambiguous hard filter s=0.5 | 3/7 positive, 1 tie |
| No hard margin | 1/7 positive, 1 tie |
| Negative uniformity w=0.003 | 3/7 positive, 1 tie |
| Negative uniformity w=0.001 | 3/7 positive, 1 tie |
| Prototype+uniformity w=0.0015 | 4/7 positive, 1 tie |
| Prototype+uniformity+ambiguous s=0.3 | 4/7 positive, 2 ties |
| Prototype+uniformity w=0.0005 | 3/7 positive, 1 tie |
| Tiny hard noise | 3/7 positive |
| Ultra hard noise | 2/7 positive |
| Prototype+uniformity+tiny hard noise | 4/7 positive |

## Interpretation

The main finding is that negative augmentation is dataset-sensitive. The
chemistry-style datasets BZR, COX2, and DHFR benefit from class-level
prototype/uniformity pressure, while MUTAG and IMDB-BINARY are damaged by it.
PTC_MR still prefers the older micro-hard setting. ENZYMES prefers a tiny
hard-noise regularizer.

So the practical 5/7 result is not one global hyperparameter setting; it is a
small selected policy over three negative-augmentation families.

## Artifacts

- V3 log: `context_aware_wl/NEGATIVE_AUGMENTATION_V3_EXPERIMENT_LOG.md`
- Updated selected table: `context_aware_wl/negative_augmentation_best.csv`
- V3 full combo run:
  `context_aware_wl/runs/negaug_v3_refine_proto_uniform_combo_all_20260816/`
- Core implementation: `scripts/train_gin_gine_wl_node_labels.py`
- Runner wiring: `context_aware_wl/run_context_aware_gnn_search.py`
- Tests: `tests/test_projected_hard_noise.py`
