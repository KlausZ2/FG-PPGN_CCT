# Negative Augmentation Results

Date: 2026-08-09

Update: a 2026-08-15 V2 follow-up found a slightly better ENZYMES setting:
ultra-micro `hard_noise` reaches `0.4317 +/- 0.0564`, replacing the earlier
`0.4267 +/- 0.0546` selected ENZYMES row. See
`context_aware_wl/NEGATIVE_AUGMENTATION_V2_RESULTS.md`.

Second update: a 2026-08-16 V3 follow-up found a dataset-aware selected
negative-augmentation policy with positive gains on 5/7 datasets. See
`context_aware_wl/NEGATIVE_AUGMENTATION_V3_RESULTS.md`.

This sweep keeps the context-aware WL guidance and replaces the SVM endpoint with trainable GNN backbones. The new experiments add synthetic negative-pair losses inside `WLContrastiveLoss`.

## Implementation

- Context-aware connection: each run first reads the strongest context-aware WL-SVM candidate configs, builds the selected 1-WL/2-WL/context kernels, and uses those kernels as pairwise guidance for the GNN contrastive loss. The GNN still trains with supervised graph classification loss plus WL-guided contrastive loss.
- Scheme 1, `random_noise`: all different-label in-batch graph pairs are treated as negative pairs. Gaussian noise is added to the target embedding, clamped so the perturbation norm is at most a ratio of the original pair distance, then a margin loss penalizes high cosine similarity to the anchor.
- Scheme 2, `hard_noise`: different-label pairs that are close in the fixed WL/context kernel space, or have high learned affinity in `ca_learned`, get weighted more strongly. The same clamped Gaussian negative perturbation loss is applied only with these hard-negative weights.
- Scheme 3, `dimdrop_noise`: dimensions are scored by dropping one embedding dimension at a time and recomputing a supervised contrastive proxy. Dimensions whose removal increases loss, plus a top-fraction fallback, receive stronger noise for hard-negative perturbations.
- Code anchors: `scripts/train_gin_gine_wl_node_labels.py` `WLContrastiveLoss`, `_noise_margin_loss`, `_dimension_drop_mask`; CLI/report plumbing in `context_aware_wl/run_context_aware_gnn_search.py`.

The dimdrop idea was inspired by the Khan-GCL hard-negative/critical-feature direction, but this implementation does not add KAN layers. It uses GNN embeddings and drop-one-dimension scoring instead.

Reference used for the inspiration note: Khan-GCL arXiv page, https://arxiv.org/abs/2505.15103.

## Resource Use

At the start, GPUs 4-7 were idle. The sweep used GPUs 4 and 5 only, matching the request to use about half of the idle GPUs. CPU use came from the two concurrent Python training processes plus PyG data loading.

## Sweep Settings

| Group | Protocol | Schemes | Main noise/weight settings |
|---|---|---|---|
| `screen_random_strong` | 25 epochs, 3 folds | random | std 0.05, samples 2, max-ratio 0.5, random weight 0.10 |
| `screen_hard_strong` | 25 epochs, 3 folds | hard | std 0.04, samples 2, max-ratio 0.5, hard weight 0.20 |
| `screen_dimdrop_strong` | 25 epochs, 3 folds | dimdrop | std 0.03, samples 2, max-ratio 0.5, dimdrop weight 0.15, top-frac 0.25, margin 0.02, multiplier 4.0 |
| `low_hard` | 50 epochs, 5 folds | hard | std 0.015, samples 1, max-ratio 0.25, hard weight 0.03 |
| `low_dimdrop` | 50 epochs, 5 folds | dimdrop | std 0.01, samples 1, max-ratio 0.25, dimdrop weight 0.03, top-frac 0.15, margin 0.03, multiplier 2.0 |
| `micro_hard` | 50 epochs, 5 folds | hard | std 0.005, samples 1, max-ratio 0.15, hard weight 0.01 |
| `micro_random_hard` | 50 epochs, 5 folds | random + hard | std 0.005, samples 1, max-ratio 0.15, random weight 0.005, hard weight 0.005 |
| `target_hard` | 50 epochs, 5 folds | hard | PTC: std 0.005/weight 0.02; ENZYMES: std 0.01/weight 0.02 |
| `target_random` | 50 epochs, 5 folds | random | PTC: std 0.005/weight 0.01; ENZYMES: std 0.01/weight 0.02 |

There was also a partial strong `hard+dimdrop` run on MUTAG. It was stopped after the early result was low and did not change any best result.

## Best Negative-Augmentation Result Per Dataset

| Dataset | Previous context-GNN | Best negaug | Delta | Best negaug group/run |
|---|---:|---:|---:|---|
| MUTAG | 0.8718 +/- 0.0673 | 0.8612 +/- 0.0678 | -0.0107 | `micro_random_hard` / `negaug_refine_microrandhard_mutag_20260809` |
| PTC_MR | 0.6394 +/- 0.0758 | 0.6425 +/- 0.0568 | +0.0031 | `micro_hard` / `negaug_refine_microhard_ptc_20260809` |
| ENZYMES | 0.4250 +/- 0.0450 | 0.4267 +/- 0.0546 | +0.0017 | `low_hard` / `negaug_refine_lowhard_enzymes_20260809` |
| IMDB-BINARY | 0.7530 +/- 0.0424 | 0.7400 +/- 0.0336 | -0.0130 | `low_hard` / `negaug_refine_lowhard_imdb_cox2_20260809` |
| BZR | 0.8642 +/- 0.0351 | 0.8493 +/- 0.0257 | -0.0148 | `micro_hard` / `negaug_refine_microhard_bzr_20260809` |
| COX2 | 0.8160 +/- 0.0352 | 0.8032 +/- 0.0444 | -0.0128 | `low_hard` / `negaug_refine_lowhard_imdb_cox2_20260809` |
| DHFR | 0.7963 +/- 0.0285 | 0.7910 +/- 0.0433 | -0.0053 | `low_hard` / `negaug_refine_lowhard_dhfr_20260809` |

## Scheme-Level Bests

| Group | MUTAG | PTC_MR | ENZYMES | IMDB-BINARY | BZR | COX2 | DHFR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `screen_random_strong` | 0.8400 | 0.5640 | 0.3468 | 0.7130 | 0.8099 | 0.7816 | 0.7091 |
| `screen_hard_strong` | 0.8454 | 0.5523 | 0.3582 | 0.7070 | 0.8222 | 0.7816 | 0.7209 |
| `screen_dimdrop_strong` | 0.8508 | 0.5524 | 0.3514 | 0.7111 | 0.8074 | 0.7816 | 0.7064 |
| `low_hard` | 0.8559 | 0.6049 | 0.4267 | 0.7400 | 0.8420 | 0.8032 | 0.7910 |
| `low_dimdrop` | 0.8395 | n/a | 0.4167 | n/a | n/a | n/a | 0.7857 |
| `micro_hard` | 0.8504 | 0.6425 | 0.4200 | 0.7370 | 0.8493 | 0.8032 | 0.7910 |
| `micro_random_hard` | 0.8612 | 0.6217 | 0.3983 | 0.7380 | 0.8469 | 0.7946 | 0.7857 |
| `target_hard` | n/a | 0.6279 | 0.4133 | n/a | n/a | n/a | n/a |
| `target_random` | n/a | 0.6251 | 0.4050 | n/a | n/a | n/a | n/a |

## Current Best After This Sweep

| Dataset | Selected context-GNN | Best non-context baseline | Context-aware WL-SVM | Outcome |
|---|---:|---:|---:|---|
| MUTAG | 0.8718 +/- 0.0673 | GraphCL 0.8936 | 0.9094 +/- 0.0223 | keep previous context-GNN |
| PTC_MR | 0.6425 +/- 0.0568 | SimGRACE 0.6248 | 0.7064 +/- 0.0344 | negaug improves GNN and beats non-context baseline, not SVM |
| ENZYMES | 0.4267 +/- 0.0546 | GIN+soft WLCL 0.3267 | 0.5983 +/- 0.0266 | negaug improves GNN and beats non-context baseline, not SVM |
| IMDB-BINARY | 0.7530 +/- 0.0424 | GIN+soft WLCL 0.7510 | 0.7470 +/- 0.0075 | keep previous context-GNN; still slightly above both listed baselines |
| BZR | 0.8642 +/- 0.0351 | DGK+SVM 0.8495 | 0.9012 +/- 0.0078 | keep previous context-GNN; beats non-context baseline, not SVM |
| COX2 | 0.8160 +/- 0.0352 | GIN+soft WLCL 0.8009 | 0.8501 +/- 0.0150 | keep previous context-GNN; beats non-context baseline, not SVM |
| DHFR | 0.7963 +/- 0.0285 | DGK+SVM 0.8148 | 0.8598 +/- 0.0283 | keep previous context-GNN; below listed baselines |

## Takeaways

- Strong synthetic negatives consistently hurt. The first screening round showed large drops on every dataset, especially PTC_MR, ENZYMES, BZR, and DHFR.
- Hard negatives are the only useful variant, and only when extremely weak. `micro_hard` improves PTC_MR by +0.0031; `low_hard` improves ENZYMES by +0.0017. Both gains are small relative to fold std, so they should be treated as weak positive signals rather than decisive wins.
- Random different-label negatives do not help in this code path. The random-only targeted runs and random+hard sweep did not beat pure hard negatives.
- Dimdrop/independent-dimension noise did not improve any tested dataset. The drop-one-dimension proxy appears too noisy for these small graph benchmarks, or it needs a different feature scorer than the current supervised contrastive proxy.
- No GNN variant in this sweep beats the context-aware WL-SVM results. The best practical outcome is to keep the previous GNN best for five datasets and use the new weak hard-negative settings for PTC_MR and ENZYMES.
