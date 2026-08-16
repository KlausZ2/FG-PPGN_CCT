# Negative Augmentation Results

Date: 2026-08-09

Update: a 2026-08-15 V2 follow-up found a slightly better ENZYMES setting:
ultra-micro `hard_noise` reaches `0.4317 +/- 0.0564`, replacing the earlier
`0.4267 +/- 0.0546` selected ENZYMES row. See
`context_aware_wl/NEGATIVE_AUGMENTATION_V2_RESULTS.md`.

Second update: a 2026-08-16 V3 follow-up found a dataset-aware selected
negative-augmentation policy with positive gains on 5/7 datasets. See
`context_aware_wl/NEGATIVE_AUGMENTATION_V3_RESULTS.md`.

Third update: a stricter 2026-08-16 V4 follow-up found a single-method-family
solution: `prototype_margin + negative_uniformity`, with per-dataset weight
tuning only, improves 5/7 datasets. See
`context_aware_wl/NEGATIVE_AUGMENTATION_V4_RESULTS.md`.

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
| PTC_MR | 0.6394 +/- 0.0758 | 0.6511 +/- 0.0267 | +0.0117 | `proto_uniform_w001_v4` / `negaug_v4_refine_ptc_proto_uniform_w001_20260816` |
| ENZYMES | 0.4250 +/- 0.0450 | 0.4350 +/- 0.0343 | +0.0100 | `proto_uniform_combo_v3` / `negaug_v3_refine_proto_uniform_combo_all_20260816` |
| IMDB-BINARY | 0.7530 +/- 0.0424 | 0.7400 +/- 0.0336 | -0.0130 | `low_hard` / `negaug_refine_lowhard_imdb_cox2_20260809` |
| BZR | 0.8642 +/- 0.0351 | 0.8667 +/- 0.0275 | +0.0025 | `proto_uniform_combo_v3` / `negaug_v3_refine_proto_uniform_combo_all_20260816` |
| COX2 | 0.8160 +/- 0.0352 | 0.8204 +/- 0.0451 | +0.0044 | `proto_uniform_combo_v3` / `negaug_v3_refine_proto_uniform_combo_all_20260816` |
| DHFR | 0.7963 +/- 0.0285 | 0.7975 +/- 0.0447 | +0.0012 | `proto_uniform_combo_v3` / `negaug_v3_refine_proto_uniform_combo_all_20260816` |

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
| PTC_MR | 0.6511 +/- 0.0267 | SimGRACE 0.6248 | 0.7064 +/- 0.0344 | unified prototype+uniformity improves GNN and beats non-context baseline, not SVM |
| ENZYMES | 0.4350 +/- 0.0343 | GIN+soft WLCL 0.3267 | 0.5983 +/- 0.0266 | unified prototype+uniformity improves GNN and beats non-context baseline, not SVM |
| IMDB-BINARY | 0.7530 +/- 0.0424 | GIN+soft WLCL 0.7510 | 0.7470 +/- 0.0075 | keep previous context-GNN; still slightly above both listed baselines |
| BZR | 0.8667 +/- 0.0275 | DGK+SVM 0.8495 | 0.9012 +/- 0.0078 | unified prototype+uniformity improves GNN and beats non-context baseline, not SVM |
| COX2 | 0.8204 +/- 0.0451 | GIN+soft WLCL 0.8009 | 0.8501 +/- 0.0150 | unified prototype+uniformity improves GNN and beats non-context baseline, not SVM |
| DHFR | 0.7975 +/- 0.0447 | DGK+SVM 0.8148 | 0.8598 +/- 0.0283 | unified prototype+uniformity improves GNN but remains below listed baselines |

## Takeaways

- Strong synthetic noisy negatives consistently hurt. The first screening round showed large drops on every dataset, especially PTC_MR, ENZYMES, BZR, and DHFR.
- The current best negative augmentation is not synthetic noise; it is the weak `prototype_margin + negative_uniformity` method family. With per-dataset weight tuning, it improves 5/7 datasets under the 50-epoch/5-fold protocol.
- Extremely weak hard negatives were useful in earlier sweeps, but V4 replaces the selected PTC_MR and ENZYMES rows with stronger prototype+uniformity results.
- Random different-label negatives do not help in this code path. The random-only targeted runs and random+hard sweep did not beat pure hard negatives.
- Dimdrop/independent-dimension noise did not improve any tested dataset. The drop-one-dimension proxy appears too noisy for these small graph benchmarks, or it needs a different feature scorer than the current supervised contrastive proxy.
- No GNN variant in this sweep beats the context-aware WL-SVM results on MUTAG, PTC_MR, ENZYMES, BZR, or DHFR. The best practical GNN outcome is now CA-GNN/NegAug with weak prototype+uniformity on PTC_MR, ENZYMES, BZR, COX2, and DHFR, while MUTAG and IMDB-BINARY remain better without negative augmentation.
