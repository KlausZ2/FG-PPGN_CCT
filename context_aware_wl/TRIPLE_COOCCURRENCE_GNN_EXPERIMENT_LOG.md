# Triple Co-occurrence Context-GNN Experiment Log

Date: 2026-08-10 UTC.

## Scope and preservation

- The historical files `run_context_aware_gnn_search.py`,
  `run_context_aware_small3.py`, and `gnn_context_aware_best.csv` were not
  edited by this experiment.
- The new implementation is isolated in
  `run_triple_cooccur_context_aware_gnn.py` and writes to new run directories.
- Every dataset keeps the backbone, fusion, hidden width, layer count,
  dropout, WL depths, mask, optimizer, and GNN seed from its row in
  `gnn_context_aware_best.csv`.
- The changed component is the base-color embedding objective, and only when
  the saved historical variant has `base_mode=cooccur`.
- MUTAG, PTC_MR, and BZR historically use `base_mode=random`. They are retained
  as end-to-end no-op controls; forcing them to a co-occurrence base would
  confound this experiment with a base-representation change.

## Implemented objective

The historical sampled pair SGNS objective is kept unchanged. For a weighted,
same-graph sample of three distinct colors `(a,b,c)`, the new positive loss is:

```text
L3 = mean_i softplus(
       -cos(e_i, normalize(sum_{j != i} e_j)) / triple_temperature
     )
Lcolor = Lpair-SGNS + triple_weight * L3
```

This is not implemented as the three ordinary pairs `(a,b)`, `(a,c)`, and
`(b,c)`: each positive score depends nonlinearly on the joint center of the
other two colors. The original negative sampling remains active and supplies
anti-collapse pressure.

Recorded diagnostics include positive pair/triple counts, final pair and
triple losses, fixed-sample triple cosine before and after training, and final
random-color dot-product statistics.

## Verification before search

- Python compile check passed.
- The scoped project suite initially passed 9/9 tests; after adding a batching
  edge-case regression test, the final suite passed 10/10.
- A zero triple weight dispatches to the historical trainer exactly; the unit
  test checks bitwise equality of the returned embedding.
- Unit tests check deterministic sampling and guarantee three distinct colors.
- An ENZYMES 1-epoch/2-fold end-to-end GPU smoke run completed and wrote all
  expected kernel, training, and metadata artifacts.

## Time-bounded hyperparameter exploration

Only small, directly relevant parameters were explored: triple loss weight,
triple samples per graph, and triple temperature. The GNN/historical context
configuration was not retuned.

### Stage 1: fast engineering screen

Four affected datasets were screened for 10 epochs and 2 folds.

| Setting `(weight,samples,temp)` | Macro score | Delta vs pair-only |
|---|---:|---:|
| pair-only | 0.5811 | reference |
| `(0.10,32,0.5)` | 0.5818 | +0.0007 |
| `(0.25,64,0.5)` | 0.5803 | -0.0007 |
| `(0.50,64,0.5)` | 0.5858 | +0.0047 |
| `(0.25,64,1.0)` | 0.5872 | +0.0062 |

Protocol caveat found during the run: in the shared splitter, 2-fold nested CV
uses the same fold for validation and test. Therefore this stage is only an
engineering screen and was not used as a valid validation-only selection.

### Stage 2: disjoint validation/test rescreen

The two promising candidates and pair-only were rerun for 12 epochs and 3
folds, where validation and test folds are distinct. Selection used macro mean
validation accuracy across ENZYMES, IMDB-BINARY, COX2, and DHFR.

| Setting `(weight,samples,temp)` | Macro validation | Delta vs pair-only |
|---|---:|---:|
| pair-only | **0.5682** | reference |
| `(0.50,64,0.5)` | 0.5664 | -0.0019 |
| `(0.25,64,1.0)` | 0.5628 | -0.0055 |

Neither nonzero candidate beat pair-only in this short rescreen. Because the
requested algorithm still needed a full test, `(0.50,64,0.5)` was selected as
the better of the two nonzero settings. The runner default was updated to this
setting.

## Full evaluation

- 50 epochs, 5-fold nested protocol, seed 20260712.
- All seven datasets were run with the new runner.
- The four affected co-occurrence datasets were also rerun with triple weight
  zero in the same code/environment.
- Final result table and analysis:
  `context_aware_wl/TRIPLE_COOCCURRENCE_GNN_RESULTS.md`.
- Machine-readable comparison:
  `context_aware_wl/triple_cooccur_full_comparison.csv`.
- Final test commands:
  - `pytest -q tests`: 10 passed;
  - `pytest -q`: blocked during collection by the two external HTML benchmark
    files that are both named `wl_test.py`;
  - `pytest -q --import-mode=importlib`: 10 passed, confirming that isolated
    import mode resolves the unrelated third-party name collision.

## Run directories

- New full runs: `context_aware_wl/runs/triple_cooccur_full_*_new/`
- Pair-only controls: `context_aware_wl/runs/triple_cooccur_full_*_pair_ref/`
- First screen: `context_aware_wl/runs/triple_cooccur_screen_*/`
- Three-fold rescreen: `context_aware_wl/runs/triple_cooccur_screen3_*/`
