# Triple Co-occurrence Context-Aware GNN Results

Date: 2026-08-10 UTC.

## Main result

The table is intentionally shown before interpretation. `Pair-only rerun` is
the controlled reference from the same new runner/environment. `Pre-change
best CA-GNN` is the strongest context-aware GNN-family result available before
this experiment, including the clustered follow-up where it was stronger.

| Dataset | Triple actually applied? | Pair+triple runner | Pair-only rerun | Delta vs pair | Pre-change best CA-GNN | Delta vs pre-change | Best model overall after this run |
|---|---|---:|---:|---:|---:|---:|---|
| MUTAG | No: historical base is random | 0.8505 +/- 0.0612 | N/A | N/A | 0.8718 +/- 0.0673 | -0.0213 | **GraphCL: 0.8936** |
| PTC_MR | No: historical base is random | **0.6513 +/- 0.0244** | N/A | N/A | 0.6425 +/- 0.0568 | +0.0088 | **CA-GNN random-base rerun: 0.6513** |
| ENZYMES | Yes | 0.3917 +/- 0.0594 | **0.4000 +/- 0.0435** | -0.0083 | 0.4267 +/- 0.0546 | -0.0350 | **CA-SVM (fair): 0.5367** |
| IMDB-BINARY | Yes | 0.7420 +/- 0.0289 | 0.7410 +/- 0.0398 | +0.0010 | **0.7530 +/- 0.0424** | -0.0110 | **CA-GNN/NegAug: 0.7530** |
| BZR | No: historical base is random | 0.8543 +/- 0.0297 | N/A | N/A | 0.8666 +/- 0.0186 | -0.0123 | **CA-SVM (fair): 0.8814** |
| COX2 | Yes | 0.8096 +/- 0.0352 | 0.8224 +/- 0.0340 | -0.0129 | **0.8247 +/- 0.0486** | -0.0151 | **Clustered CA-GNN: 0.8247** |
| DHFR | Yes | 0.7843 +/- 0.0306 | 0.7870 +/- 0.0359 | -0.0026 | 0.7963 +/- 0.0285 | -0.0119 | **CA-SVM (fair): 0.8214** |

On the four datasets where the algorithm actually changed, macro accuracy is
0.6819 versus 0.6876 for the controlled pair-only rerun: **-0.0057 absolute
(-0.57 percentage points)**. It improves only IMDB-BINARY, by 0.0010, which is
far smaller than its fold standard deviations. This experiment therefore does
not establish a performance improvement.

Across all seven rows, the new runner's macro accuracy is 0.7262 versus 0.7402
for the strongest pre-change context-GNN-family results, a delta of **-0.0140**.
That seven-dataset number mixes four real triple changes with three no-op
random-base reruns, so the controlled four-dataset delta above is the primary
algorithm comparison.

PTC_MR's new numerical best is explicitly a **triple no-op**: its saved best
configuration uses random color vectors. The +0.0088 versus the older selected
artifact is a fresh stochastic rerun and must not be attributed to the new
objective.

## All baseline models

All locally consolidated baseline families are included. Protocols are not
perfectly identical: the new result is one selected triple setting; CA-SVM is
validation-selected but transductive in unlabeled kernel construction; several
historical rows are search-best; and official SSL rows have no parsed standard
deviation.

| Dataset | Pair+triple runner | Pair-only rerun | Clustered CA-GNN | CA-SVM (fair) | CA-GNN/NegAug | CA-MLP | CA-MLP direct | WLCL | GraphCL | HTML | SimGRACE | NGNN | PPGN | GSN | DGK+SVM | GCN | GraphSAGE | GAT | GIN | PNA | DGCNN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MUTAG | 0.8505 +/- 0.0612 | N/A | 0.8556 +/- 0.0762 | 0.8407 +/- 0.0572 | 0.8718 +/- 0.0673 | 0.8508 +/- 0.0553 | 0.8349 | 0.8664 +/- 0.0768 | **0.8936** | 0.8719 | 0.8664 | 0.8680 +/- 0.0670 | 0.7605 +/- 0.0511 | 0.8290 +/- 0.0972 | 0.7872 +/- 0.0836 | 0.6755 +/- 0.0196 | 0.6811 +/- 0.0264 | 0.6650 +/- 0.0087 | 0.7659 +/- 0.0520 | 0.7603 +/- 0.0764 | 0.8505 +/- 0.0513 |
| PTC_MR | **0.6513 +/- 0.0244** | N/A | 0.6368 +/- 0.0613 | 0.5900 +/- 0.0475 | 0.6425 +/- 0.0568 | 0.6343 +/- 0.0555 | 0.6082 | 0.6076 +/- 0.0369 | 0.6106 | 0.5670 | 0.6248 | 0.5820 +/- 0.0790 | 0.5490 +/- 0.0891 | 0.5559 +/- 0.0654 | 0.5788 +/- 0.0277 | 0.5664 +/- 0.0548 | 0.5635 +/- 0.0480 | 0.5613 +/- 0.0451 | 0.5813 +/- 0.0217 | 0.5987 +/- 0.0399 | 0.5813 +/- 0.0667 |
| ENZYMES | 0.3917 +/- 0.0594 | 0.4000 +/- 0.0435 | 0.4183 +/- 0.0420 | **0.5367 +/- 0.0352** | 0.4267 +/- 0.0546 | 0.4717 +/- 0.0314 | 0.4367 | 0.3267 +/- 0.0335 | 0.2917 | 0.3150 | 0.2783 | 0.3150 +/- 0.0760 | 0.1683 +/- 0.0193 | 0.2967 +/- 0.0504 | 0.3200 +/- 0.0323 | 0.2583 +/- 0.0558 | 0.2433 +/- 0.0153 | 0.2233 +/- 0.0382 | 0.2867 +/- 0.0407 | 0.2033 +/- 0.0296 | 0.3183 +/- 0.0509 |
| IMDB-BINARY | 0.7420 +/- 0.0289 | 0.7410 +/- 0.0398 | 0.7470 +/- 0.0354 | 0.7180 +/- 0.0314 | **0.7530 +/- 0.0424** | 0.7310 +/- 0.0180 | 0.7220 | 0.7510 +/- 0.0275 | 0.7140 | 0.7180 | 0.7150 | 0.7200 +/- 0.0410 | 0.6990 +/- 0.0357 | 0.7310 +/- 0.0206 | 0.6640 +/- 0.0231 | 0.7390 +/- 0.0328 | 0.7170 +/- 0.0277 | 0.7200 +/- 0.0274 | 0.7410 +/- 0.0287 | 0.6350 +/- 0.0444 | 0.7240 +/- 0.0150 |
| BZR | 0.8543 +/- 0.0297 | N/A | 0.8666 +/- 0.0186 | **0.8814 +/- 0.0203** | 0.8642 +/- 0.0351 | 0.8568 +/- 0.0262 | 0.8321 | 0.8420 +/- 0.0207 | 0.8346 | 0.8026 | 0.8001 | 0.7980 +/- 0.0710 | 0.8024 +/- 0.0122 | 0.7802 +/- 0.0217 | 0.8495 +/- 0.0257 | 0.8097 +/- 0.0292 | 0.7852 +/- 0.0178 | 0.7877 +/- 0.0037 | 0.8222 +/- 0.0233 | 0.8024 +/- 0.0244 | 0.8026 +/- 0.0293 |
| COX2 | 0.8096 +/- 0.0352 | 0.8224 +/- 0.0340 | **0.8247 +/- 0.0486** | 0.8137 +/- 0.0184 | 0.8160 +/- 0.0352 | 0.7752 +/- 0.0177 | 0.7517 | 0.8009 +/- 0.0192 | 0.7816 | 0.7816 | 0.7858 | 0.7920 +/- 0.0500 | 0.7816 +/- 0.0041 | 0.7859 +/- 0.0109 | 0.7837 +/- 0.0108 | 0.7924 +/- 0.0188 | 0.7816 +/- 0.0079 | 0.7816 +/- 0.0041 | 0.7795 +/- 0.0306 | 0.7880 +/- 0.0040 | 0.7795 +/- 0.0075 |
| DHFR | 0.7843 +/- 0.0306 | 0.7870 +/- 0.0359 | 0.7936 +/- 0.0187 | **0.8214 +/- 0.0231** | 0.7963 +/- 0.0285 | 0.8096 +/- 0.0266 | 0.7989 | 0.6931 +/- 0.0434 | 0.6706 | 0.6495 | 0.7620 | 0.6560 +/- 0.0600 | 0.6018 +/- 0.0162 | 0.7408 +/- 0.0268 | 0.8148 +/- 0.0321 | 0.6058 +/- 0.0189 | 0.5965 +/- 0.0470 | 0.6032 +/- 0.0135 | 0.6164 +/- 0.0076 | 0.6005 +/- 0.0188 | 0.6335 +/- 0.0681 |

## Analysis after the tables

### What the diagnostics establish

The new loss did optimize the intended local geometry. Across the eight
affected WL-order embeddings, fixed-sample mean within-triple pairwise cosine
rose from approximately `[-0.010, 0.015]` before training to `[0.111, 0.320]`
after training. Each order saw roughly 149k to 318k pair positives and 149k to
313k distinct triple positives. Thus the null result is not explained by an
inactive implementation.

At graph-kernel level, however, the change was modest. Pair+triple kernels have
off-diagonal Pearson correlation `0.9765..0.9999` with their pair-only
counterparts, with mean absolute changes `0.0012..0.0210`. The objective
substantially compacts sampled color triples while mostly preserving graph-pair
ordering.

Same-label minus different-label kernel separation also does not track final
accuracy. It decreases slightly on both IMDB-BINARY orders, both DHFR orders,
and both ENZYMES orders. It increases slightly on both COX2 orders even though
COX2 accuracy falls by 0.0129. Therefore a simple global class-mean separation
explanation is not supported.

### Most plausible interpretation, with limits

The evidence is consistent with redundancy/over-smoothing: the historical pair
objective already pulls all sampled same-graph color pairs together, while the
joint-center loss adds stronger compactness pressure to heterogeneous colors
that happen to share a graph. That can erase role distinctions without adding
much new graph-level ordering. This is a plausible inference from the geometry
and kernel diagnostics, not a proven causal mechanism.

It is not possible to make a firmer claim from these artifacts:

- only one final seed was run;
- the shared result object stores fold mean/std, not fold-level predictions or
  paired errors, so a paired significance/error-overlap test cannot be done;
- IMDB-BINARY's +0.0010 is much smaller than either run's fold variation;
- `ca_learned` can transform pair features nonlinearly, so static kernel
  separation is not a complete account of its learned guidance;
- the final nonzero setting was selected after short screening and therefore
  has selection bias.

The defensible conclusion is: **the three-color joint objective works as
implemented, but in this formulation it does not improve the historical
context-aware GNN; keep the pre-change model as the selected version.**

## Artifacts and verification

- New runner: `context_aware_wl/run_triple_cooccur_context_aware_gnn.py`
- Numerical tests: `tests/test_triple_cooccur_context.py`
- Search/modification log:
  `context_aware_wl/TRIPLE_COOCCURRENCE_GNN_EXPERIMENT_LOG.md`
- Machine-readable final table:
  `context_aware_wl/triple_cooccur_full_comparison.csv`
- Full new runs: `context_aware_wl/runs/triple_cooccur_full_*_new/`
- Full pair controls: `context_aware_wl/runs/triple_cooccur_full_*_pair_ref/`
- Scoped project tests: 10 passed.
- Repository tests with isolated imports: 10 passed
  (`pytest -q --import-mode=importlib`). Plain `pytest -q` is blocked during
  collection by duplicate `wl_test.py` module names in two external HTML
  benchmark directories; this is an existing third-party layout issue.
