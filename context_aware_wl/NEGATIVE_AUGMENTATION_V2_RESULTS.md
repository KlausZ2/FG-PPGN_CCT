# Negative Augmentation V2 Results

Date: 2026-08-15 UTC.

Update: V3 on 2026-08-16 found a dataset-aware selected negative-augmentation
policy that improves 5/7 datasets relative to no-negative CA-GNN. See
`context_aware_wl/NEGATIVE_AUGMENTATION_V3_RESULTS.md`.

## Summary

This run tested stronger negative-augmentation ideas on top of the selected
CA-GNN configurations. Most generated-negative variants still over-regularized.
The only selected improvement is on ENZYMES:

| Dataset | Previous Selected CA-GNN/NegAug | Best V2 Result | Delta | Selected? |
|---|---:|---:|---:|---|
| ENZYMES | 0.4267 +/- 0.0546 | **0.4317 +/- 0.0564** | +0.0050 | Yes |
| PTC_MR | 0.6425 +/- 0.0568 | 0.6191 +/- 0.0309 | -0.0234 | No |
| BZR | 0.8642 +/- 0.0351 | 0.8616 +/- 0.0311 | -0.0026 | No |
| COX2 | 0.8160 +/- 0.0352 | 0.8010 +/- 0.0380 | -0.0150 | No |

The selected ENZYMES setting is:

```text
run: negaug_v2_refine_ultramicro_hard_ptc_enz_20260815_222841
scheme: hard_noise
noise std: 0.0025
noise samples: 1
max noise/distance ratio: 0.10
hard-negative weight: 0.005
model/fusion: DGCNN + ca_learned
context config: ca_cooccur_graph, h1=3, h2=1, mask=[]
```

## What Was Tried

The external scan pointed to three useful principles: importance-aware feature
perturbation, critical-dimension hard negatives, and class-balanced
counterfactual negatives. These were implemented in latent CA-GNN space because
the current trainer already has graph labels, WL/context hard-negative
weights, and graph embeddings inside `WLContrastiveLoss`.

New implemented schemes:

- `adaptive_dim_projected_noise`: identifies important dimensions from
  batch-local Fisher separation, dimension independence, and the old dimdrop
  proxy; then applies projected hard-negative noise with separate important
  versus unimportant multipliers.
- `balanced_hard_mixup`: chooses at most one hard negative per alternative
  class and creates a near-anchor latent mixup hard negative.

Both were tested and retained in code, but neither is selected: same-protocol
screen gains did not survive 50-epoch/5-fold refinement.

## Key Attempts

| Attempt | Main Setting | Best Useful Signal | Final Decision |
|---|---|---:|---|
| Combo adaptive + balanced | stacked V2 schemes | none | Rejected; large drops on PTC_MR/ENZYMES/IMDB-BINARY. |
| Adaptive-only soft | low noise, critical dimensions | BZR +0.0123 in 25e/3f screen | Rejected; refine did not beat history. |
| Balanced-only | alpha 0.08, no Gaussian noise | ENZYMES +0.0083 in screen | Rejected; weaker than ultra-micro hard. |
| Hard reweight low | boost 0.5, margin weight 0.2 | ENZYMES +0.0155 in screen | Rejected; moved to boost-only/no-margin checks. |
| Boost-only | boost 0.5, margin weight 0.0 | PTC_MR +0.0291, ENZYMES +0.0235 in screen | Rejected; refine below history. |
| No-margin | boost 1.0, margin weight 0.0 | ENZYMES 0.4233 | Rejected; close but below history. |
| Ultra-micro hard | hard_noise std 0.0025, ratio 0.10, weight 0.005 | ENZYMES 0.4317 | Selected for ENZYMES. |
| Nano/small hard around best | weight/std variants | none above 0.4317 | Rejected. |
| Samples/boost around best | samples=2 or hard-logit boost=1.5 | none above 0.4317 | Rejected. |

## Interpretation

The data continue to show that these CA-GNN runs are sensitive to synthetic
negative pressure. Class-balanced and critical-dimension ideas are reasonable
mechanistically, but in this implementation they do not beat the simpler
micro hard-negative perturbation. The winning setting is even weaker than the
previous low-hard setup, suggesting ENZYMES benefits from a tiny hard-negative
regularizer while larger perturbations disrupt useful class structure.

PTC_MR did not improve beyond the previous `micro_hard` selected result. The
best new PTC_MR refine was 0.6191, below the selected 0.6425.

## Artifacts

- Full experiment log:
  `context_aware_wl/NEGATIVE_AUGMENTATION_V2_EXPERIMENT_LOG.md`
- Updated selected table:
  `context_aware_wl/negative_augmentation_best.csv`
- Selected ENZYMES run:
  `context_aware_wl/runs/negaug_v2_refine_ultramicro_hard_ptc_enz_20260815_222841/`
- New code paths:
  `adaptive_dim_projected_noise` and `balanced_hard_mixup` in
  `scripts/train_gin_gine_wl_node_labels.py`
- Tests:
  `tests/test_projected_hard_noise.py`
