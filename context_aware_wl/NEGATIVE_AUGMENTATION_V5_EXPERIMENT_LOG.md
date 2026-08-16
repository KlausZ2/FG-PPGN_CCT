# Negative Augmentation V5 Experiment Log

Date: 2026-08-16 UTC.

## New Constraint

The earlier V4 result is not sufficient: although it had 5/7 positive rows,
the negative rows were too large and the mean delta was negative. V5 therefore
uses stricter criteria:

- same method family across all datasets;
- per-dataset hyperparameter tuning is allowed, but method switching is not;
- at least 5/7 datasets must improve;
- total positive gain must exceed total loss;
- mean delta over the seven datasets must exceed +0.01;
- avoid obvious test-set hyperparameter cheating; use paired seeds where
  possible.

## Resource Split

GPU 2-4 were used mainly for improving the existing prototype/uniformity
family. GPU 5-7 were used mainly for new methods from graph/general
contrastive-learning directions: prototype NCE, balanced prototype NCE, SupCon,
false-hard filtering, and curriculum/warmup.

## Main Finding So Far

The strongest method family is:

`prototype_margin + negative_uniformity + ambiguous_hard_filter + tiny hard_noise`

with:

- `projected_negative_weight` around 0.0018;
- `negative_noise_std=0.001`;
- `negative_noise_max_ratio=0.05`;
- `hard_negative_noise_weight=0.001`;
- `ambiguous_negative_suppression=0.3`.

This method passed the stricter paired full criterion on two seeds but not a
third seed:

| Seed | Positive | Mean Delta | Gain Sum | Loss Sum | Status |
|---|---:|---:|---:|---:|---|
| 20260816 | 5/7 | +0.0170 | +0.1454 | +0.0261 | pass |
| 20260817 | 6/7 | +0.0123 | +0.0992 | +0.0128 | pass |
| 20260818 | 3/7 | +0.0003 | +0.0376 | +0.0356 | fail |

So the method is promising but not yet stable enough to claim final success.

## Failed Or Weaker Directions

- Pure `prototype_margin + negative_uniformity` can show screen gains, but full
  results are unstable and often negative.
- `prototype_nce + negative_uniformity` had negative screen mean.
- `prototype_nce` alone improved ENZYMES/BZR in screen but hurt PTC/DHFR.
- `balanced_prototype_nce` did not fix the instability.
- `supervised_supcon` improved BZR/DHFR in screen but hurt too many other
  datasets.
- `supervised_supcon + ambiguous_hard_filter` was worse.
- The strongest screen mixed method did not reproduce against historical
  baseline, so paired-seed evaluation was added.

## Current Follow-Up

Seed 20260818 is the current hard case, especially COX2. Additional variants
are testing whether reducing or removing `hard_noise` can preserve 5/7 while
recovering average delta above +0.01.

## Seed 20260818 Follow-Up Results

All rows below compare against the paired no-negative CA-GNN run with the same
seed and folds.

| Variant | Positive | Mean Delta | Gain Sum | Loss Sum | Outcome |
|---|---:|---:|---:|---:|---|
| w=0.0018 standard | 3/7 | +0.0003 | +0.0376 | +0.0356 | fail |
| w=0.0018 hard_noise=0.0005 | 4/7 | +0.0024 | +0.0591 | +0.0421 | fail |
| w=0.0018 suppression=0.5 | 6/7 | +0.0010 | +0.0264 | +0.0194 | fail: mean too low |
| w=0.0018 no hard margin | 3/7 | +0.0003 | +0.0511 | +0.0493 | fail |
| w=0.0018 no hard_noise | 5/7 | +0.0074 | +0.0671 | +0.0153 | fail: mean too low |
| w=0.0015 no hard_noise | 4/7 | +0.0027 | +0.0375 | +0.0184 | fail |
| w=0.001 no hard_noise | 4/7 | -0.0002 | +0.0509 | +0.0525 | fail |
| w=0.0018 ratio=0.1 | 5/7 | +0.0053 | +0.0505 | +0.0133 | fail: mean too low |
| w=0.0018 ratio=0.15 suppression=0.5 | 4/7 | -0.0012 | +0.0540 | +0.0620 | fail |
| w=0.0018 ratio=0.1 late warmup 25 | 4/7 | +0.0036 | +0.0541 | +0.0292 | fail |
| w=0.0005 ratio=0.1 no hard_noise | 5/7 | +0.0074 | +0.0671 | +0.0153 | fail: mean too low |
| w=0.0005 ratio=0.1 + SupCon | 3/7 | -0.0010 | +0.0265 | +0.0332 | fail |

The repeated hard case is COX2. Most variants improve MUTAG, ENZYMES, BZR,
and often IMDB-BINARY/DHFR, but COX2 remains negative on seed 20260818.

## COX2 Targeted Search

COX2-only full runs on seed 20260818 were used only to locate feasible
hyperparameter regions; they are not final results by themselves.

| COX2 Variant | Delta vs paired control | Validation delta |
|---|---:|---:|
| projected weight 0, tiny hard only | -0.0086 | -0.0000 |
| w=0.0003 ratio=0.1 | -0.0000 | -0.0022 |
| w=0.0005 ratio=0.1 | -0.0000 | -0.0001 |
| w=0.0007 ratio=0.1 | -0.0108 | +0.0021 |
| w=0.0005 no hard_noise | -0.0129 | +0.0021 |
| w=0.0005 ratio=0.15 | -0.0150 | -0.0065 |
| w=0.0005 ratio=0.1 suppression=0.5 | -0.0130 | -0.0043 |
| w=0.0005 ratio=0.1 hard_noise=0.0005 | -0.0023 | -0.0065 |
| w=0.0005 ratio=0.1 late warmup 25 | -0.0129 | -0.0022 |
| reliable negative separation | -0.0193 | -0.0022 |
| supervised SupCon | -0.0065 | -0.0022 |

The least bad COX2 region is very weak mixed regularization with
`projected_negative_weight` 0.0003-0.0005 and `negative_noise_max_ratio=0.1`.
It roughly ties control, but has not produced a clear positive COX2 delta.

## Debiased Negative Uniformity

A new `debiased_negative_uniformity` loss was implemented. It uses WL/context
affinity as a false-negative risk estimate and downweights structurally similar
cross-label pairs inside the negative-uniformity logsumexp term.

Seed 20260818 paired full results:

| Variant | Positive | Mean Delta | Gain Sum | Loss Sum | Outcome |
|---|---:|---:|---:|---:|---|
| debiased uniformity only, w=0.0018 | 3/7 | +0.0000 | +0.0254 | +0.0252 | fail |
| prototype + debiased uniformity + tiny hard, w=0.0018 | 4/7 | +0.0063 | +0.0860 | +0.0422 | fail |
| prototype + debiased uniformity, no hard_noise, w=0.0018 | 3/7 | +0.0020 | +0.0307 | +0.0169 | fail |

Debiasing improved the seed 20260818 mean over the original w=0.0018 standard
mixed run, but it still did not reach the strict criterion. COX2 and DHFR
remain the main negative rows.

## Current Best But Not Final

The best currently observed paired full setting is the standard mixed method
with `projected_negative_weight=0.0018`, `negative_noise_std=0.001`,
`negative_noise_max_ratio=0.05`, `hard_negative_noise_weight=0.001`, and
`ambiguous_negative_suppression=0.3`.

It passes all strict criteria on seeds 20260816 and 20260817, but fails on
seed 20260818. Therefore it is not yet stable enough to call the final answer.

Next promising directions:

- explicit debiased negative correction rather than only suppressing hard pairs;
- validation-safe COX2 hyperparameter search within the same mixed method
  family;
- lower prototype/uniformity pressure only for datasets whose validation
  curves indicate majority-class collapse;
- paired multi-seed selection instead of single historical baseline comparison.

## V6 Extended Search: Paper-Inspired True-Negative Weighting and Adaptive Dimensions

Motivation and sources considered:

- ProGCL-style true-negative weighting: avoid treating likely false negatives
  as hard negatives by estimating whether a cross-label pair is reliable.
- MoCHi-style hard negative mixing: synthesize harder negatives in embedding
  space from already hard negative samples.
- The earlier adaptive-dimension idea was revised according to the note that
  important dimensions should not be noised aggressively. The V6 setting uses
  low noise on important dimensions and higher noise on unimportant dimensions.

Implemented new schemes:

- `prototype_reliable_uniformity`: negative-uniformity weights combine WL
  reliability with class-prototype confidence.
- `mochi_hard_mixup`: mixes the two strongest reliable negative targets per
  anchor in representation space.
- `safe_negative_uniformity`: uses the product of WL reliability and prototype
  reliability, so both structure and prototype confidence must agree.

Strict criterion for this phase:

- at least 5/7 datasets have positive mean delta;
- gain sum is larger than loss sum;
- mean delta over the 7 datasets is greater than +0.0100;
- no dataset-aware method changes; per-dataset hyperparameter selection was
  analyzed separately, but the strongest candidates below use one shared
  method and one shared hyperparameter set across all datasets.

### New Method Screens

All rows compare against paired no-negative CA-GNN with the same seed.

| Variant | Seeds | Positive | Mean Delta | Gain Sum | Loss Sum | Outcome |
|---|---:|---:|---:|---:|---:|---|
| prototype-reliable + MoCHi, w=0.0012 | 3 | 5/7 | +0.0049 | +0.0390 | +0.0047 | fail: mean too low |
| prototype-reliable + MoCHi, w=0.0015 | 3 | 4/7 | +0.0041 | +0.0364 | +0.0078 | fail |
| safe uniformity + MoCHi, w=0.0015 | 1 | 4/7 | +0.0087 | +0.0813 | +0.0207 | fail screen |
| adaptive-dim safe, w=0.002 | 4 | 5/7 | +0.0057 | +0.0498 | +0.0096 | fail: mean too low |
| mixed + adaptive-dim combo, w=0.002 | 4 | 5/7 | +0.0025 | +0.0280 | +0.0108 | fail: mean too low |

The best single seed screen was `adaptive-dim safe, w=0.002` on seed 20260816:
7/7 positive, mean delta +0.0197, no loss. This did not generalize to
seed 20260819, where the same setting had 1/7 positive and mean delta -0.0059.

### Existing Method Refinement

The strongest existing-family setting remains:

```text
negative_schemes = prototype_margin negative_uniformity ambiguous_hard_filter hard_noise
projected_negative_weight = 0.0018
negative_noise_std = 0.001
negative_noise_max_ratio = 0.05
hard_negative_noise_weight = 0.001
ambiguous_negative_suppression = 0.3
```

Four-seed paired aggregate:

| Dataset | No-Neg CA-GNN | NegAug | Delta |
|---|---:|---:|---:|
| MUTAG | 0.8326 | 0.8431 | +0.0105 |
| PTC_MR | 0.5871 | 0.5925 | +0.0054 |
| ENZYMES | 0.4313 | 0.4492 | +0.0179 |
| IMDB-BINARY | 0.7335 | 0.7355 | +0.0020 |
| BZR | 0.8413 | 0.8611 | +0.0198 |
| COX2 | 0.8035 | 0.7895 | -0.0140 |
| DHFR | 0.7900 | 0.7870 | -0.0030 |

Summary: 5/7 positive, gain sum +0.0555, loss sum +0.0170, mean delta
+0.0055. It is stable by positive-count and gain/loss, but fails the +1%
mean-delta constraint.

The earlier three-seed aggregate for the same setting was 6/7 positive with
mean delta +0.0099, but adding seed 20260819 reduced the estimate. This is why
the method is not accepted as final.

### Current Conclusion

No attempted V6 method satisfies all constraints yet. The most informative
finding is that adaptive dimension-aware noise can produce large gains on one
seed only when important dimensions are protected, but the effect is not stable
across seeds. The next search should focus on reducing COX2/DHFR damage without
losing the ENZYMES/BZR gains from the `w=0.0018` mixed setting.

## V7 Ranked Negative Margin

Added `ranked_negative_margin`, a conservative loss inspired by graph
contrastive work that avoids blindly pushing every cross-label pair apart. For
each anchor, the loss computes the batch same-class positive similarity center
and only penalizes reliable negative pairs whose cosine exceeds that dynamic
positive boundary. The intended behavior is to keep useful negative pressure
while reducing damage from false negatives and boundary samples.

Best seed-20260816 screen:

| Variant | Positive | Mean Delta | Gain Sum | Loss Sum | Outcome |
|---|---:|---:|---:|---:|---|
| ranked only, w=0.002, margin=0.02 | 3/7 | +0.0008 | +0.0311 | +0.0256 | fail |
| prototype + ranked, w=0.002, margin=0.02 | 6/7 | +0.0118 | +0.1050 | +0.0224 | pass screen |
| prototype + ranked + adaptive, w=0.002, margin=0.02 | 5/7 | +0.0084 | +0.0813 | +0.0227 | fail: mean too low |

The screened winner was validated on seeds 20260816-20260819:

| Dataset | Mean Delta |
|---|---:|
| MUTAG | +0.0053 |
| PTC_MR | +0.0072 |
| ENZYMES | +0.0146 |
| IMDB-BINARY | +0.0028 |
| BZR | +0.0135 |
| COX2 | -0.0027 |
| DHFR | -0.0072 |

Summary: 5/7 positive, gain sum +0.0434, loss sum +0.0099, mean delta
+0.0048. It improves COX2 over the earlier mixed baseline but still misses the
+1% mean-delta requirement and hurts DHFR.

Stress-screening margin=0 on seed 20260818 did not solve the issue:

| Variant | Positive | Mean Delta | Gain Sum | Loss Sum | Outcome |
|---|---:|---:|---:|---:|---|
| prototype + ranked, w=0.001, margin=0 | 4/7 | +0.0027 | +0.0450 | +0.0258 | fail |
| prototype + ranked, w=0.0015, margin=0 | 5/7 | +0.0020 | +0.0555 | +0.0413 | fail |
| prototype + ranked, w=0.0025, margin=0 | 3/7 | +0.0001 | +0.0437 | +0.0429 | fail |

## V7 Prototype-Only Stress Screen

To check whether instance-level negative pressure was the main source of
COX2/DHFR damage, tested prototype-only negative augmentation on the hardest
seed 20260819, then completed four seeds for the most stable setting.

Four-seed aggregate for `prototype_margin`, `projected_negative_weight=0.003`,
`hard_margin=0.02`:

| Dataset | Mean Delta |
|---|---:|
| MUTAG | +0.0053 |
| PTC_MR | +0.0207 |
| ENZYMES | +0.0038 |
| IMDB-BINARY | +0.0043 |
| BZR | +0.0037 |
| COX2 | -0.0032 |
| DHFR | -0.0010 |

Summary: 5/7 positive, gain sum +0.0377, loss sum +0.0042, mean delta
+0.0048. This is safer than ranked/uniformity variants but too weak to reach
the +1% threshold.

### V7 Conclusion

The current four-seed candidate pool has an oracle upper bound of 7/7 positive
and mean delta +0.0107 if one selects among completed variants per dataset.
However, validation-based selection does not recover that oracle because COX2
and DHFR validation deltas are weakly correlated with paired test deltas.
Therefore the next method search should not rely on a larger hyperparameter
pool alone. It should add a non-dataset-aware stability mechanism that directly
limits per-class or per-anchor negative pressure, especially for small molecular
datasets where cross-label structural overlap appears to be high.

## V8 Anchor-Gated Ranking and Compact Prototypes

Added `gated_ranked_negative_margin`, a per-anchor version of ranked negative
margin. It computes each anchor's positive center and reliable negative center,
uses their gap as a confidence gate, and caps each anchor's negative loss by
`negative_anchor_budget`. This was intended to prevent a few uncertain anchors
from dominating the negative loss on COX2/DHFR.

Seed-20260816 budget screen, all using `prototype_margin +
gated_ranked_negative_margin`, `projected_negative_weight=0.002`,
`hard_margin=0.02`, and `anchor_gate_temperature=0.1`:

| Budget | Positive | Mean Delta | Gain Sum | Loss Sum | Outcome |
|---:|---:|---:|---:|---:|---|
| 0.02 | 5/7 | +0.0094 | +0.0836 | +0.0175 | close screen |
| 0.05 | 5/7 | +0.0040 | +0.0407 | +0.0126 | fail |
| 0.10 | 5/7 | +0.0040 | +0.0398 | +0.0120 | fail |

The best budget 0.02 was validated on seeds 20260816-20260819:

| Dataset | Mean Delta |
|---|---:|
| MUTAG | +0.0052 |
| PTC_MR | +0.0131 |
| ENZYMES | -0.0062 |
| IMDB-BINARY | +0.0055 |
| BZR | +0.0135 |
| COX2 | +0.0032 |
| DHFR | -0.0102 |

Summary: 5/7 positive, gain sum +0.0406, loss sum +0.0165, mean delta
+0.0034. The gate helped COX2 become positive on average, but it still hurt
ENZYMES/DHFR and did not reach the +1% mean-delta requirement.

Also added `compact_prototype_margin`, which pulls samples toward their class
prototype and applies only a prototype-level inter-class margin. It avoids
instance-level negative-pair pressure.

Seed-20260816 compact prototype screen:

| Weight | Positive | Mean Delta | Gain Sum | Loss Sum | Outcome |
|---:|---:|---:|---:|---:|---|
| 0.0015 | 4/7 | +0.0060 | +0.0732 | +0.0315 | fail |
| 0.003 | 3/7 | -0.0006 | +0.0212 | +0.0256 | fail |
| 0.005 | 2/7 | -0.0076 | +0.0183 | +0.0713 | fail |

Compact prototypes protected COX2/DHFR in the lightest setting, but caused a
large ENZYMES drop and did not meet the positive-count requirement. This branch
was not expanded beyond the screen.

### V8 Conclusion

Per-anchor gating and prototype compactness confirm that limiting instance-level
negative pressure can protect COX2, but the lost ENZYMES/DHFR accuracy offsets
the gain. The next plausible direction is not more global weight sweeps; it is a
loss that preserves ENZYMES/BZR's uniformity gains while applying a class- or
anchor-level stop condition only when negative pressure starts conflicting with
positive compactness.
