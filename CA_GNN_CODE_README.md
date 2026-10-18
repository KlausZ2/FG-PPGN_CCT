# CA-GNN model code

> **Status: latest version currently in use**  
> Snapshot date: **2026-08-22 (UTC)**  
> Release branch: `ca-gnn-latest`  
> Release tag: `ca-gnn-current-20260822`

The 2026-09-30 pair-mode update adds retained ordered/unordered entry points
and a per-dataset selected profile with generative negative augmentation.
The original release metadata above refers to the earlier code snapshot.

This branch is a code-only snapshot of the current CA-GNN implementation. It
contains model/training code and the active hyperparameter profiles only. It
does **not** contain datasets, experimental reports, run logs, result tables,
checkpoints, plots, or other generated artifacts.

## Architecture at a glance

CA-GNN has two parallel views of every graph:

1. **Context-aware WL view.** Node labels are refined into 1-WL and 2-WL
   color-count features. Each WL color receives a base embedding, then a
   graph-local context vector and scalar statistics (WL round, count, graph
   proportion, IDF, and graph mass) are added. Aggregating the contextualized
   colors gives a graph representation and one or more CA-WL similarity
   kernels. Exact 2-WL can be replaced with a second 1-WL bank for large
   datasets.
2. **Trainable GNN view.** A selectable GIN, GINE, DGCNN, GCN, GraphSAGE, GAT,
   or PNA encoder produces a graph embedding. DGCNN uses global sort pooling;
   the other backbones use sum/mean pooling. A classifier head predicts the
   graph label and a projection head produces normalized contrastive features.

The two views meet in the training objective:

```text
graph -> CA-WL affinity kernels -------------------+
                                                   |-> WL-guided contrastive loss
graph -> GNN encoder -> pooled embedding -> projector+
                         |
                         +-> classifier -> cross-entropy
```

The total objective is classification cross-entropy plus a weighted CA-WL
contrastive term. CA-WL affinity controls same-class positive weights and hard
negative pressure. The active semantic sampler is
`contextual_infonce_lcb_sparse_consistent`: for each anchor it derives a safe
negative boundary from the lower confidence bound of same-class CA affinity,
focuses denominator mass on negatives below that boundary, preserves the
per-anchor negative mass, and applies the same importance weights to InfoNCE,
hard-logit boosting, and the embedding margin.

### Optional node-addition validation-gradient gate

The node-addition hard-negative path computes exact 1-WL and exact 2-WL for the
same candidate, then fuses their similarities using the anchor class's two WL
scalars. It mines candidates that are close in GNN projection space but far
under this class-weighted joint WL score; neither WL view is used as a
sequential pre-filter. An optional evaluation budget is fail-closed: candidates
whose joint 1-WL/2-WL score was not computed are ignored and cannot pass. It can
then apply a validation-gradient gate. Once per epoch, the implementation
computes the full validation-fold cross-entropy gradient. For every candidate
passing the structural gate it computes the candidate hard-negative gradient
and keeps the candidate only when their cosine is at least the configured
threshold.
The cosine is measured over shared GNN encoder parameters only: classifier and
projector heads are excluded because they are not shared by both objectives.
This mode requires nested CV with disjoint validation and test folds; test
graphs are never used to construct the gradient reference.

The current experiment uses a staged grid with paired baseline and
strict/no-alignment controls. The three smallest datasets evaluate every
eligible anchor (one of four generated candidates per anchor):

```bash
python scripts/run_validation_gradient_alignment_grid.py \
  --datasets MUTAG PTC_MR COX2 \
  --edge-ratios 0.05 0.10 0.20 \
  --alignment-thresholds -0.10 -0.05 0.0 0.05 0.10 \
  --wl-iterations 3 --wl2-iterations 1 \
  --max-wl-candidates-per-anchor 1 \
  --max-wall-seconds 3600 \
  --include-controls
```

If that stage finishes within one hour, ENZYMES and IMDB-BINARY use a
fail-closed cap of eight jointly evaluated anchors per training batch. All
other generated candidates are recorded as ignored, never accepted:

```bash
python scripts/run_validation_gradient_alignment_grid.py \
  --datasets ENZYMES IMDB-BINARY \
  --edge-ratios 0.05 0.10 0.20 \
  --alignment-thresholds -0.10 -0.05 0.0 0.05 0.10 \
  --wl-iterations 3 --wl2-iterations 1 \
  --max-wl-candidates-per-anchor 1 \
  --max-wl-anchors-per-batch 8 \
  --jobs-per-gpu 8 --cpu-threads-per-job 1 \
  --max-wall-seconds 8900 \
  --include-controls
```

Higher-cap feasibility runs for PROTEINS and NCI1 did not finish complete
conditions before the original timeout. After the user extended the total
budget from three to five hours, their formal runs were restarted continuously
to the new deadline with caps four and one, respectively. Stopped partial files
are excluded from every summary:

```bash
python scripts/run_validation_gradient_alignment_grid.py \
  --datasets PROTEINS \
  --edge-ratios 0.05 0.10 0.20 \
  --alignment-thresholds -0.10 -0.05 0.0 0.05 0.10 \
  --wl-iterations 3 --wl2-iterations 1 \
  --max-wl-candidates-per-anchor 1 \
  --max-wl-anchors-per-batch 4 \
  --jobs-per-gpu 3 --cpu-threads-per-job 1 \
  --max-wall-seconds 10800 \
  --include-controls

python scripts/run_validation_gradient_alignment_grid.py \
  --datasets NCI1 \
  --edge-ratios 0.05 0.10 0.20 \
  --alignment-thresholds -0.10 -0.05 0.0 0.05 0.10 \
  --wl-iterations 3 --wl2-iterations 1 \
  --max-wl-candidates-per-anchor 1 \
  --max-wl-anchors-per-batch 1 \
  --jobs-per-gpu 3 --cpu-threads-per-job 1 \
  --max-wall-seconds 10800 \
  --include-controls
```

The full seven-dataset grid completed successfully: 7/7 datasets, with no
missing result artifacts. Among the five datasets with jointly evaluated
candidates, the best single global setting was 20% added-edge ratio and a
validation-gradient threshold of -0.10 (macro OOF 69.22%, +0.85 percentage
points versus baseline and +0.33 versus strict/no-alignment). IMDB-BINARY and
COX2 had no eligible classes under the scalar threshold and are treated as
null controls. Detailed per-condition metrics and all 133 OOF confusion
matrices are in
`context_aware_wl/NODE_ADDITION_VALIDATION_GRADIENT_JOINTSW_ALL7_REPORT.md`;
the machine-readable table is
`context_aware_wl/node_addition_validation_gradient_jointsw_all7.csv`.

## Code layout

- `context_aware_wl/run_context_aware_gnn_search.py`: main runner, CA-WL/GNN
  fusion, dataset specialization, and parallel execution.
- `context_aware_wl/run_ca_gnn_best.py`: current profile, including semantic
  negative sampling, node-addition augmentation, and per-dataset pair modes.
- `context_aware_wl/run_ca_gnn_ordered.py` and `run_ca_gnn_unordered.py`:
  retained fixed-pair versions with the same augmentation settings.
- `context_aware_wl/run_context_aware_small3.py`: context-aware WL color and
  graph-kernel construction.
- `scripts/train_gin_gine_wl_node_labels.py`: GNN backbones, projection and
  classifier heads, contrastive/semantic losses, CV training, and evaluation.
- `scripts/disagreement_augmentation.py`: optional online graph-candidate
  generation and metric/encoder disagreement calibration.
- `scripts/node_addition_hard_negatives.py`: class-biased node addition,
  WL/GNN candidate mining, and optional validation-gradient alignment.
- `scripts/run_node_addition_hard_negative_experiment.py`: thin paired-protocol
  driver for node-addition conditions.
- `scripts/run_recent_gnn_datasets.py`: basic WL feature/kernel helpers.
- `configs/ca_gnn_current.csv`: current backbone and CA-WL profile per dataset;
  its `wl2_pair_mode` column selects ordered or unordered pairs. It contains
  hyperparameters only, not experiment metrics.
- `configs/ca_gnn_ordered.csv` and `configs/ca_gnn_unordered.csv`: fixed-mode
  profiles, preserving all other model hyperparameters.
- `configs/ca_gnn_genaug_negative.json`: semantic interpolation weights and
  per-dataset budgets for generated-negative evaluation.
- `configs/semantic_lcb_sparse_consistent.json`: current semantic interpolation
  profile.

## Environment

The snapshot was checked with Python 3.9.13, PyTorch 2.5.1, and PyTorch
Geometric 2.6.1. Install the minimal Python dependencies with:

```bash
python -m pip install -r requirements-ca-gnn.txt
```

## Run the current profile

`TUDataset` downloads the requested public datasets at runtime; no dataset is
stored in this branch.

Unless a command explicitly overrides `--datasets`, “all datasets” in the
current project means: `MUTAG`, `PTC_MR`, `ENZYMES`, `IMDB-BINARY`, `COX2`,
`PROTEINS`, and `NCI1`.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python context_aware_wl/run_ca_gnn_best.py \
  --datasets MUTAG PTC_MR ENZYMES IMDB-BINARY COX2 PROTEINS NCI1 \
  --run-name ca_gnn_current
```

This entry point defaults to seed 20260712, 50 epochs, five-fold nested CV,
semantic negative sampling, and node-addition hard negatives with the
20% added-edge / -0.10 validation-gradient profile. Both the global 2-WL
features and online candidate mining use the selected pair mode. IMDB-BINARY
and COX2 produced no eligible candidates under the existing class-scalar
threshold in this experiment, so no generated-negative loss was applied there.

To reproduce either fixed version, replace the entry point with
`run_ca_gnn_ordered.py` or `run_ca_gnn_unordered.py` and give it a separate
`--run-name`. Both implementations are preserved in the shared WL routines.
The lower-level runner accepts `--wl2-pair-mode auto|ordered|unordered`;
`auto` reads the profile when `--use-best-gnn-configs` is enabled and otherwise
uses ordered pairs. An explicit mode overrides the CSV. Legacy CSVs without
the column continue to use ordered pairs.

Per-dataset gains, losses, actual augmentation counts, and comparisons with
the previous run without generative augmentation are recorded in
[WL2_PAIR_ABLATION_GENAUG_RESULTS.md](context_aware_wl/WL2_PAIR_ABLATION_GENAUG_RESULTS.md)
and [wl2_pair_genaug_selection.csv](context_aware_wl/wl2_pair_genaug_selection.csv).
Selection uses this single-seed comparison; the selected mean is descriptive
and is not an independent estimate after selection. BZR and DHFR were not
tested in this experiment and keep ordered pairs.

Generated datasets, run outputs, checkpoints, and reports are ignored by the
included `.gitignore` and are not part of this code release.

## Optional disagreement-driven augmentation

Add `disagreement_augmentation` to `--negative-schemes` to generate a mixed
candidate pool online and train on the candidate with maximum graph-metric vs.
encoder disagreement. The small3 experiment used the screened defaults shown
below:

```bash
python context_aware_wl/run_context_aware_gnn_search.py \
  --datasets MUTAG PTC_MR BZR \
  --models auto \
  --use-best-gnn-configs \
  --best-gnn-config-csv configs/ca_gnn_current.csv \
  --negative-schemes contextual_infonce_lcb_sparse_consistent disagreement_augmentation \
  --per-dataset-negative-config configs/semantic_lcb_sparse_consistent.json \
  --disagreement-candidates 8 \
  --disagreement-weight 0.1 \
  --disagreement-metric-tau 0.5 \
  --disagreement-min-strength 0.05 \
  --disagreement-max-strength 0.35 \
  --epochs 50 --cv-folds 5 --cv-protocol nested
```

This option is experimental and is not enabled in the current default
profile. See `context_aware_wl/DISAGREEMENT_AUGMENTATION_SMALL3_REPORT.md` for
the first controlled results.

For epoch diagnostics, add `--save-learning-curves`. This writes one CSV per
fold and a mean +/- standard-deviation PNG containing training loss, validation
loss/accuracy, disagreement, selected distances, sign proportions, and
operation proportions. Optional accuracy-based stopping is controlled by
`--early-stopping-patience`, `--early-stopping-min-epochs`, and
`--early-stopping-min-delta`. The curve-selected small3 results are documented
in `context_aware_wl/DISAGREEMENT_AUGMENTATION_CURVE_SELECTED_REPORT.md`.
