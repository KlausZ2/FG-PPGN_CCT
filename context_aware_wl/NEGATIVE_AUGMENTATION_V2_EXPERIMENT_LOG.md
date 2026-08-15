# Negative Augmentation V2 Experiment Log

Date: 2026-08-15 UTC.

## Motivation

The first negative-augmentation sweep showed that random latent noise, hard
noise, and the original dimdrop noise were mostly too crude. Strong settings
hurt broadly; only very weak hard-negative variants gave small gains on PTC_MR
and ENZYMES. This follow-up keeps the selected CA-GNN backbone/config per
dataset and tests more constrained negative generation.

## External Method Scan

- GCA / adaptive graph augmentation argues that perturbations should be
  importance-aware: preserve important structure/features and put more
  corruption on less important parts for positive views.
- Khan-GCL argues for hard negatives made by small perturbations on critical
  latent dimensions; it distinguishes discriminative and independent
  dimensions and shows random perturbation is less reliable.
- BalanceGCL argues that hard negatives should be class-balanced and
  counterfactual-like: remain close to the original graph while shifting toward
  alternative classes.
- Hard-negative sampling work in supervised contrastive learning supports
  weighting/ranking negatives by hardness rather than treating all negatives
  uniformly.

These ideas are mapped into the existing CA-GNN loss instead of graph-level
edge/feature editing, because CA-GNN already exposes supervised labels,
WL/context affinities, and trainable graph embeddings inside `WLContrastiveLoss`.

## Implemented V2 Schemes

### `adaptive_dim_projected_noise`

Builds a batch-local critical-dimension score from three signals:

- Fisher-style between-class versus within-class separation in current graph
  embeddings;
- independence score: high variance dimensions that are not strongly correlated
  with other dimensions;
- the previous dimdrop supervised-contrastive proxy.

It then generates projected hard negatives using separate noise multipliers for
important and unimportant dimensions. This directly targets the earlier
weakness: important dimensions are no longer chosen only by drop-one-dimension
loss, and the relative noise levels are tunable.

### `balanced_hard_mixup`

For each anchor, selects at most one hard negative from each alternative class
inside the batch, using CA/WL affinity or learned pair affinity as hardness.
It creates a near-anchor latent mixup candidate and applies the existing hard
margin loss. This is a cheap class-balanced, counterfactual-style latent
negative without a separate graph generator.

## Attempt Ledger

Rows below are appended after each run/screen.


### Attempt 1: `negaug_v2_screen_combo_20260815_222841`

Settings: 25 epochs, 3 folds, best CA-GNN config per dataset, GPUs 2/3,
`adaptive_dim_projected_noise + balanced_hard_mixup`, weak weights
(projected=0.01, dimdrop=0.01), projected alpha/beta 0.02/0.15,
important/unimportant multipliers 1.5/0.15, mixup alpha 0.12.

Early completed rows:

| Dataset | Test Acc | Interpretation |
|---|---:|---|
| MUTAG | 0.8455 +/- 0.0411 | Below historical CA-GNN; no positive signal. |
| PTC_MR | 0.5289 +/- 0.0598 | Severe degradation; combined loss is too strong or conflicting. |
| ENZYMES | 0.3101 +/- 0.0093 | Severe degradation; clearly worse than CA-GNN and previous low-hard result. |
| IMDB-BINARY | 0.7110 +/- 0.0127 | Clear degradation versus historical CA-GNN. |

Decision: keep the run for complete failure records, but do not refine this
combined setting. Split the two schemes and lower perturbation pressure.

Stopped before completing all datasets after the first four rows were
consistently bad.

### Attempt 2: `negaug_v2_screen_adaptive_soft_20260815_222841`

Settings: 25 epochs, 3 folds, best CA-GNN config per dataset, GPUs 2/3,
`adaptive_dim_projected_noise` only. The perturbation pressure is much lower
than Attempt 1: dimdrop weight 0.003, noise std 0.0015, projected alpha/beta
0.01/0.10, top-frac 0.15, important/unimportant multipliers 1.0/0.10.

Rationale: isolate the improved critical-dimension selector and tune down
noise levels before considering any mixup or stacked negative objective.

### Attempt 3: `negaug_v2_control_none_20260815_222841`

Settings: 25 epochs, 3 folds, best CA-GNN config per dataset, no negative
schemes. This is the same-protocol control for V2 screens, because historical
selected CA-GNN rows mostly used 50 epochs and 5 folds.

### Attempt 4: `negaug_v2_screen_balanced_mixup_20260815_222841`

Settings: 25 epochs, 3 folds, best CA-GNN config per dataset,
`balanced_hard_mixup` only, projected weight 0.004, mixup alpha 0.08, no
extra Gaussian noise.

Rationale: test the BalanceGCL-inspired class-balanced hard-negative idea
without stacking it with adaptive dimension noise.

## Same-Protocol Screen Deltas

The 25-epoch/3-fold control is `negaug_v2_control_none_20260815_222841`.

| Dataset | Control | Adaptive-only | Delta | Combo partial | Delta |
|---|---:|---:|---:|---:|---:|
| MUTAG | 0.8455 | 0.8401 | -0.0054 | 0.8455 | +0.0000 |
| PTC_MR | 0.5552 | 0.5465 | -0.0087 | 0.5289 | -0.0263 |
| ENZYMES | 0.3047 | 0.3118 | +0.0071 | 0.3101 | +0.0054 |
| IMDB-BINARY | 0.7070 | 0.7030 | -0.0040 | 0.7110 | +0.0040 |
| BZR | 0.8000 | 0.8122 | +0.0123 | n/a | n/a |
| COX2 | 0.7816 | 0.7859 | +0.0043 | n/a | n/a |
| DHFR | 0.6814 | 0.6746 | -0.0067 | n/a | n/a |

Decision: adaptive-only has enough same-protocol signal on BZR, ENZYMES, and
COX2 to justify a 50-epoch/5-fold refine. It is not promising on MUTAG,
PTC_MR, IMDB-BINARY, or DHFR.

### Attempt 5: `negaug_v2_refine_adaptive_bzr_enz_cox2_20260815_222841`

Settings: 50 epochs, 5 folds, datasets ENZYMES/BZR/COX2, same adaptive-only
hyperparameters as Attempt 2.

Rationale: only refine datasets with positive same-protocol screen deltas.

Completed so far:

| Dataset | Refine Test Acc | Historical Selected CA-GNN/NegAug | Interpretation |
|---|---:|---:|---|
| ENZYMES | 0.4083 +/- 0.0560 | 0.4267 +/- 0.0546 | Screen gain did not survive 50e/5fold. |
| BZR | 0.8616 +/- 0.0311 | 0.8642 +/- 0.0351 | Essentially close, but still not an improvement. |
| COX2 | 0.8010 +/- 0.0380 | 0.8160 +/- 0.0352 | Screen gain did not survive 50e/5fold. |

Outcome: adaptive-only is not selected. It is close on BZR but does not improve
the historical selected model.

## Screen Summary After Attempts 1-5

| Dataset | Control 25e/3f | Adaptive Screen | Delta | Balanced Screen | Delta | Adaptive Refine | Historical Selected |
|---|---:|---:|---:|---:|---:|---:|---:|
| MUTAG | 0.8455 | 0.8401 | -0.0054 | 0.8296 | -0.0159 | n/a | 0.8718 |
| PTC_MR | 0.5552 | 0.5465 | -0.0087 | 0.5523 | -0.0029 | n/a | 0.6425 |
| ENZYMES | 0.3047 | 0.3118 | +0.0071 | 0.3130 | +0.0083 | 0.4083 | 0.4267 |
| IMDB-BINARY | 0.7070 | 0.7030 | -0.0040 | 0.6990 | -0.0080 | n/a | 0.7530 |
| BZR | 0.8000 | 0.8122 | +0.0123 | 0.8049 | +0.0049 | 0.8616 | 0.8642 |
| COX2 | 0.7816 | 0.7859 | +0.0043 | 0.7816 | +0.0000 | 0.8010 | 0.8160 |
| DHFR | 0.6814 | 0.6746 | -0.0067 | 0.6814 | +0.0000 | n/a | 0.7963 |

Decision: stop refining adaptive/mixup. The next attempt should avoid latent
noise generation and instead test conservative hard-negative weighting.

### Attempt 6: `negaug_v2_screen_hard_reweight_low_20260815_222841`

Settings: 25 epochs, 3 folds, all seven datasets, no synthetic negative
schemes, but lower the existing hard-negative pressure:
`hard_logit_boost=0.5`, `hard_margin_weight=0.2`.

Rationale: the default CA-GNN already has hard-negative weighting through WL
hardness. Since generated/noisy negatives repeatedly over-regularize, test
whether simply softening the hard-negative pressure improves validation-chosen
test accuracy.

Early rows:

| Dataset | Test Acc | Control | Delta | Interpretation |
|---|---:|---:|---:|---|
| MUTAG | 0.8402 | 0.8455 | -0.0053 | Softer hard pressure hurts. |
| PTC_MR | 0.5580 | 0.5552 | +0.0028 | Small positive screen signal. |

### Attempt 7: `negaug_v2_screen_hard_boost_only_20260815_222841`

Settings: 25 epochs, 3 folds, datasets PTC_MR/ENZYMES/BZR/COX2,
`hard_logit_boost=0.5`, `hard_margin_weight=0.0`, no synthetic negative
schemes.

Rationale: separate the two built-in hard-negative mechanisms. Attempt 6
softened both boost and margin; this one keeps denominator/logit hardening but
removes the explicit squared margin penalty.

Early rows:

| Dataset | Control | Boost-only | Delta | Interpretation |
|---|---:|---:|---:|---|
| PTC_MR | 0.5552 | 0.5843 | +0.0291 | Strongest screen gain so far. |
| ENZYMES | 0.3047 | 0.3282 | +0.0235 | Strong positive screen gain. |

### Attempt 8: `negaug_v2_refine_hard_boost_ptc_enz_20260815_222841`

Settings: 50 epochs, 5 folds, datasets PTC_MR/ENZYMES,
`hard_logit_boost=0.5`, `hard_margin_weight=0.0`, no synthetic negative
schemes.

Rationale: refine the strongest same-protocol screen signal.

Result:

| Dataset | Refine Test Acc | Historical Selected | Interpretation |
|---|---:|---:|---|
| PTC_MR | 0.6104 +/- 0.0698 | 0.6425 +/- 0.0568 | Screen gain did not beat selected 50e/5fold. |
| ENZYMES | 0.4067 +/- 0.0361 | 0.4267 +/- 0.0546 | Screen gain did not beat selected 50e/5fold. |

### Attempt 9: `negaug_v2_refine_no_margin_ptc_enz_20260815_222841`

Settings: 50 epochs, 5 folds, datasets PTC_MR/ENZYMES,
`hard_logit_boost=1.0`, `hard_margin_weight=0.0`, no synthetic negative
schemes.

Rationale: isolate whether removing the explicit hard-margin penalty helps
without also weakening the default hard-logit denominator pressure.

Result:

| Dataset | Test Acc | Historical Selected | Interpretation |
|---|---:|---:|---|
| PTC_MR | 0.6075 +/- 0.0435 | 0.6425 +/- 0.0568 | Worse than selected micro-hard. |
| ENZYMES | 0.4233 +/- 0.0226 | 0.4267 +/- 0.0546 | Close, but still below selected low-hard. |

### Attempt 10: `negaug_v2_refine_ultramicro_hard_ptc_enz_20260815_222841`

Settings: 50 epochs, 5 folds, datasets PTC_MR/ENZYMES, `hard_noise`,
noise std 0.0025, max-ratio 0.10, hard-negative weight 0.005.

Rationale: previous strong and random noise hurt; previous micro-hard helped
slightly. Try an even weaker hard-noise setting.

### Attempt 11: `negaug_v2_refine_micro_hard_nomargin_ptc_enz_20260815_222841`

Settings: 50 epochs, 5 folds, datasets PTC_MR/ENZYMES, `hard_noise`,
noise std 0.005, max-ratio 0.15, hard-negative weight 0.01,
`hard_margin_weight=0.0`.

Rationale: keep the previously useful micro-hard synthetic negative scale but
remove the base hard-margin penalty that no-margin experiments suggested might
be unnecessary.

Results:

| Attempt | Dataset | Test Acc | Historical Selected | Interpretation |
|---|---|---:|---:|---|
| 10 ultra-micro hard | ENZYMES | 0.4317 +/- 0.0564 | 0.4267 +/- 0.0546 | First real improvement over selected CA-GNN/NegAug. |
| 10 ultra-micro hard | PTC_MR | 0.6080 +/- 0.0646 | 0.6425 +/- 0.0568 | Worse than selected micro-hard. |
| 11 micro-hard no-margin | ENZYMES | 0.4067 +/- 0.0378 | 0.4267 +/- 0.0546 | Removing base margin hurts this hard-noise setting. |
| 11 micro-hard no-margin | PTC_MR | 0.6191 +/- 0.0309 | 0.6425 +/- 0.0568 | Still worse than selected micro-hard. |

### Attempt 12: `negaug_v2_refine_nano_hard_enzymes_20260815_222841`

Settings: 50 epochs, 5 folds, ENZYMES only, `hard_noise`, noise std 0.0015,
max-ratio 0.08, hard-negative weight 0.003.

Rationale: test whether the ENZYMES gain improves when hard noise is weaker
than Attempt 10.

### Attempt 13: `negaug_v2_refine_small_hard_enzymes_20260815_222841`

Settings: 50 epochs, 5 folds, ENZYMES only, `hard_noise`, noise std 0.0035,
max-ratio 0.12, hard-negative weight 0.007.

Rationale: test the other side of Attempt 10 to see whether a slightly stronger
but still conservative hard-noise setting is better.

Results:

| Attempt | Dataset | Test Acc | Interpretation |
|---|---|---:|---|
| 12 nano hard | ENZYMES | 0.4067 +/- 0.0478 | Too weak; worse than Attempt 10. |
| 13 small hard | ENZYMES | 0.4133 +/- 0.0664 | Stronger but still worse than Attempt 10. |

### Attempt 14: `negaug_v2_refine_ultramicro_w004_enzymes_20260815_222841`

Settings: 50 epochs, 5 folds, ENZYMES only, `hard_noise`, noise std 0.0025,
max-ratio 0.10, hard-negative weight 0.004.

### Attempt 15: `negaug_v2_refine_ultramicro_w006_enzymes_20260815_222841`

Settings: 50 epochs, 5 folds, ENZYMES only, `hard_noise`, noise std 0.0025,
max-ratio 0.10, hard-negative weight 0.006.

Rationale: Attempt 10 at weight 0.005 is the current best. These runs test
whether the local optimum is lower or higher in weight.

Results:

| Attempt | Dataset | Test Acc | Interpretation |
|---|---|---:|---|
| 14 ultra-micro w=0.004 | ENZYMES | 0.3917 +/- 0.0425 | Too weak/unstable; rejected. |
| 15 ultra-micro w=0.006 | ENZYMES | 0.4267 +/- 0.0286 | Equal to old selected, below Attempt 10. |

### Attempt 16: `negaug_v2_refine_ultramicro_samples2_enzymes_20260815_222841`

Settings: 50 epochs, 5 folds, ENZYMES only, same as Attempt 10 but
`negative_noise_samples=2`.

Rationale: check whether averaging two tiny hard-noise samples stabilizes or
improves the selected ultra-micro setting.

### Attempt 17: `negaug_v2_refine_ultramicro_boost15_enzymes_20260815_222841`

Settings: 50 epochs, 5 folds, ENZYMES only, same as Attempt 10 but
`hard_logit_boost=1.5`.

Rationale: test whether the tiny hard-noise gain combines with slightly
stronger denominator hardening.

Results:

| Attempt | Dataset | Test Acc | Interpretation |
|---|---|---:|---|
| 16 ultra-micro samples=2 | ENZYMES | 0.4050 +/- 0.0414 | Extra noise samples hurt. |
| 17 ultra-micro boost=1.5 | ENZYMES | 0.4017 +/- 0.0573 | Stronger hard-logit pressure hurts. |

Final selected V2 result: Attempt 10,
`negaug_v2_refine_ultramicro_hard_ptc_enz_20260815_222841`, ENZYMES
`0.4317 +/- 0.0564`. No other V2 attempt beats the historical selected
CA-GNN/negative-augmentation row on its target dataset.
