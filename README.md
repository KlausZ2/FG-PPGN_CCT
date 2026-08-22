# CA-GNN model code

> **Status: latest version currently in use**  
> Snapshot date: **2026-08-22 (UTC)**  
> Release branch: `ca-gnn-latest`  
> Release tag: `ca-gnn-current-20260822`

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

## Code layout

- `context_aware_wl/run_context_aware_gnn_search.py`: main runner, CA-WL/GNN
  fusion, dataset specialization, and parallel execution.
- `context_aware_wl/run_context_aware_small3.py`: context-aware WL color and
  graph-kernel construction.
- `scripts/train_gin_gine_wl_node_labels.py`: GNN backbones, projection and
  classifier heads, contrastive/semantic losses, CV training, and evaluation.
- `scripts/run_recent_gnn_datasets.py`: basic WL feature/kernel helpers.
- `configs/ca_gnn_current.csv`: current backbone and CA-WL profile per dataset;
  it contains hyperparameters only, not experiment metrics.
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

```bash
python context_aware_wl/run_context_aware_gnn_search.py \
  --datasets MUTAG PTC_MR ENZYMES IMDB-BINARY BZR COX2 DHFR \
  --models auto \
  --use-best-gnn-configs \
  --best-gnn-config-csv configs/ca_gnn_current.csv \
  --negative-schemes contextual_infonce_lcb_sparse_consistent \
  --per-dataset-negative-config configs/semantic_lcb_sparse_consistent.json \
  --epochs 50 --cv-folds 5 --cv-protocol nested \
  --run-name ca_gnn_current
```

Generated datasets, run outputs, checkpoints, and reports are ignored by the
included `.gitignore` and are not part of this code release.
