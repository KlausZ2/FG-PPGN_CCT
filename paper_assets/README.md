# FG-PPGN manuscript evidence package

The [manuscript](../paper_writing%20copy.md) studies ZINC-250K-pretrained
FG-PPGN, functional-group interventions, and an equal-logit combination with
an independently fitted GIN+RWSE. The [protocol](protocol.json) records the
datasets, scaffold assignments, training seeds, budgets, controls, and
resampling unit.

## Results

| Evidence | Files |
|---|---|
| Archived encoder and fixed-combination endpoint metrics | [Archive](results/archive/) |
| Eligible-only refit selections, partitions, and per-molecule predictions | [Refits](results/refits/) |
| Paired scaffold bootstrap intervals | [Frozen analysis](results/frozen/) |
| Refitted seed scores and external comparisons | [Refit evaluation](results/refitted/) |
| Functional-group interventions | [Interventions](results/interventions/) |
| Source-overlap and matched-chemistry checks | [Chemical diagnostics](results/chemistry/) |
| Runtime and preprocessing measurements | [Profiles](results/profile/) |
| Manuscript aggregates and coverage audit | [Tables](results/tables/) |
| Publication figures in PDF and PNG | [Figures](figures/) |

The refit directories are keyed by scaffold assignment, dataset, and training
seed. Partition arrays use the packed molecule index, with -1 for ineligible
molecules and 0, 1, and 2 for train, validation, and test. JSON files preserve
validation histories and model-selection metadata; compressed prediction files
preserve IDs, labels, and scores, including missing endpoint labels.

## Reproduction

Core preprocessing, source pretraining, downstream fitting, and baseline
commands are documented in the repository [README](../README.md) and
[baseline guide](../baseline_comparison/README.md). This directory contains the
final, immutable evidence referenced by the manuscript. Internal exploratory
workspaces, transient logs, embeddings, last-epoch states, and
paper-refit checkpoints are intentionally excluded from the release; they are
not required to inspect the submitted scores, partitions, predictions, tables,
or figures.
