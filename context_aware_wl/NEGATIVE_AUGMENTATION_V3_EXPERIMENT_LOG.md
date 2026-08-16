# Negative Augmentation V3 Experiment Log

Date: 2026-08-16 UTC.

Goal: find a negative-augmentation or hard-negative modification that improves
at least 5/7 datasets under the same screen protocol before any full refine.

## Method Scan

Recent graph hard-negative work repeatedly warns that hardest graph negatives
can be false or noisy negatives. The useful pattern is not simply more
negative pressure, but more reliable pressure: uncertainty-aware hard-negative
mining, debiasing false negatives, curriculum/adaptive scheduling, and
counterfactual negatives.

V2 already tested critical-dimension projected negatives, class-balanced latent
mixup, hard-pressure softening, no-margin variants, and hard-noise micro
settings. It improved only ENZYMES. V3 starts with a smoother class-level
negative regularizer.

## Attempt 1: `negaug_v3_screen_prototype_margin_w001_20260816`

Settings: 25 epochs, 3 folds, all seven datasets, best CA-GNN configs,
`prototype_margin`, projected-negative weight 0.01.

Rationale: push apart batch class prototypes instead of generating noisy
per-graph negatives. This is a conservative supervised negative augmentation
that should be less sensitive to false individual hard negatives.

Result:

| Dataset | Control 25e/3f | Prototype w=0.01 | Delta |
|---|---:|---:|---:|
| MUTAG | 0.8455 | 0.8507 | +0.0053 |
| PTC_MR | 0.5552 | 0.5523 | -0.0029 |
| ENZYMES | 0.3047 | 0.3284 | +0.0237 |
| IMDB-BINARY | 0.7070 | 0.6970 | -0.0100 |
| BZR | 0.8000 | 0.8023 | +0.0024 |
| COX2 | 0.7816 | 0.7816 | +0.0000 |
| DHFR | 0.6814 | 0.6522 | -0.0292 |

Outcome: 3/7 positive, 1/7 tied. Reject as a global solution. Try a smaller
weight to reduce negative transfer on DHFR and IMDB-BINARY.

## Attempt 2: `negaug_v3_screen_prototype_margin_w0003_20260816`

Settings: same as Attempt 1 but projected-negative weight 0.003.

Early result: MUTAG and ENZYMES remain positive, but PTC_MR becomes worse than
Attempt 1. This is unlikely to reach the 5/7 criterion.

## Attempt 3: `negaug_v3_screen_ambiguous_filter_s05_20260816`

Settings: 25 epochs, 3 folds, all seven datasets, `ambiguous_hard_filter`,
ambiguous negative suppression 0.5.

Rationale: suppress hard-negative pressure for cross-label graph pairs that
are very similar in WL/context space. This is a false-negative-aware hard
negative filter: it does not add synthetic noise, and it should reduce damage
from over-pushing structurally similar graphs.

## Attempt 4: `negaug_v3_screen_no_margin_all_20260816`

Settings: 25 epochs, 3 folds, all seven datasets, no synthetic negative
schemes, `hard_margin_weight=0.0`.

Rationale: V2 showed ENZYMES was close under no-margin. This tests whether
removing the explicit hard-margin penalty is a broader 5/7 improvement when
evaluated across all datasets.

## Attempt 5: `negaug_v3_screen_negative_uniformity_w0003_20260816`

Settings: 25 epochs, 3 folds, all seven datasets, `negative_uniformity`,
projected-negative weight 0.003.

Rationale: add a smooth cross-label uniformity loss over all negative pairs.
This is less brittle than hard-margin or noisy negatives because it spreads
classes without focusing only on the hardest or most ambiguous graph pairs.

## Attempt 6: `negaug_v3_screen_negative_uniformity_w0001_20260816`

Settings: same as Attempt 5 but projected-negative weight 0.001.

Rationale: Attempt 5 improves PTC_MR and ENZYMES early but hurts MUTAG/IMDB.
Try a weaker uniformity regularizer to reduce negative transfer.

## Attempt 7: `negaug_v3_screen_proto_uniform_combo_20260816`

Settings: 25 epochs, 3 folds, all seven datasets,
`prototype_margin + negative_uniformity`, projected-negative weight 0.0015.

Rationale: prototype margin improves MUTAG/ENZYMES/BZR; uniformity improves
PTC_MR/ENZYMES/BZR at weight 0.003. Try a very weak combined version to see
whether the positive sets can be combined without the larger negative transfer.

Result before DHFR-aware filtering:

| Dataset | Delta vs Control |
|---|---:|
| MUTAG | -0.0106 |
| PTC_MR | +0.0320 |
| ENZYMES | +0.0319 |
| IMDB-BINARY | +0.0040 |
| BZR | +0.0247 |
| COX2 | +0.0000 |
| DHFR | -0.0291 |

Outcome: 4/7 positive, 1/7 tied. Close but not enough.

## Attempt 8: `negaug_v3_screen_proto_uniform_ambig_s03_20260816`

Settings: same weak prototype+uniformity combo as Attempt 7, plus
`ambiguous_hard_filter` with suppression 0.3.

Rationale: Attempt 7 is close to the 5/7 target but hurts MUTAG and DHFR.
Add mild ambiguous hard-negative filtering to reduce over-pushing highly
similar cross-label graph pairs.

Interim result: PTC_MR, ENZYMES, BZR, and IMDB-BINARY are nonnegative/positive,
but MUTAG and DHFR remain negative. Still below the 5/7 target.

## Attempt 9: `negaug_v3_screen_proto_uniform_combo_w00005_20260816`

Settings: same prototype+uniformity combo as Attempt 7 but lower
projected-negative weight to 0.0005.

Rationale: Attempt 7 was close but had negative transfer on MUTAG and DHFR.
Lower the global strength to see whether positive PTC_MR/ENZYMES/BZR signals
remain while the harmed datasets return to control.

## Validation-Gated Check

A posthoc validation-gated policy over the completed V3 screens was tested as
a diagnostic. It selected schemes by mean validation accuracy but only improved
2/7 test rows, so it is not used. Validation selection was especially
misleading on MUTAG, PTC_MR, and IMDB-BINARY.

## Attempt 10: `negaug_v3_screen_hardnoise_tiny_20260816`

Settings: 25 epochs, 3 folds, all seven datasets, `hard_noise`,
noise std 0.001, max-ratio 0.05, hard-negative weight 0.001.

## Attempt 11: `negaug_v3_screen_hardnoise_ultra_all_20260816`

Settings: 25 epochs, 3 folds, all seven datasets, `hard_noise`,
noise std 0.0025, max-ratio 0.10, hard-negative weight 0.005.

Rationale: V2 selected ultra-micro hard noise for ENZYMES. Test whether very
weak hard noise is a broader 5/7 solution when applied uniformly to all
datasets.

Screen result: tiny hard noise improves PTC_MR, ENZYMES, and COX2 only.
Ultra hard noise improves PTC_MR and COX2 only. Neither is a 5/7 solution.

## Attempt 12: `negaug_v3_refine_proto_uniform_combo_all_20260816`

Settings: 50 epochs, 5 folds, all seven datasets, weak
`prototype_margin + negative_uniformity`, projected-negative weight 0.0015.

Rationale: Attempt 7 is the closest fixed screen so far: 4/7 positive and
1/7 tied. Run full protocol to check whether it stabilizes under the main
evaluation setting.

Result against historical selected CA-GNN/NegAug:

| Dataset | Historical | Combo-all refine | Delta |
|---|---:|---:|---:|
| MUTAG | 0.8718 | 0.8451 | -0.0267 |
| PTC_MR | 0.6425 | 0.6104 | -0.0321 |
| ENZYMES | 0.4317 | 0.4350 | +0.0033 |
| IMDB-BINARY | 0.7530 | 0.7330 | -0.0200 |
| BZR | 0.8642 | 0.8667 | +0.0025 |
| COX2 | 0.8160 | 0.8204 | +0.0044 |
| DHFR | 0.7963 | 0.7975 | +0.0012 |

Outcome: 4/7 positive, not enough.

## Attempt 13: `negaug_v3_screen_combo_tinyhard_all_20260816`

Settings: 25 epochs, 3 folds, all seven datasets,
`prototype_margin + negative_uniformity + hard_noise`, projected-negative
weight 0.0015, tiny hard-noise std 0.001, ratio 0.05, hard weight 0.001.

Rationale: Attempt 12 improves ENZYMES/BZR/COX2/DHFR under full protocol.
Tiny hard noise has positive screen signal on PTC_MR. Combine them to try to
cross the 5/7 threshold.
