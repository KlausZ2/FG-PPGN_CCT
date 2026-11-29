# ZINC-250K Pretraining and Three-Model Transfer on Six MoleculeNet Datasets

This repository implements the "all ordered node pairs + fixed functional-group
propagation" model described in
[`molecular_ppgn_functional_groups.md`](molecular_ppgn_functional_groups.md) as
`FG-PPGN`. It compares the model on the same ZINC-250K data and the same
scaffold-disjoint split with:

- `PPGN`: the same pair backbone as FG-PPGN, with the functional-group branch disabled;
- `GIN+RWSE`: a GIN+ model with bond features, BatchNorm, residual connections,
  feed-forward blocks, dropout, and 20-step random-walk structural encodings.

The original ZINC-250K data provide continuous `logP`, `qed`, and `SAS` values
rather than native classification labels. This project explicitly defines a binary
task, **QED >= 0.70**, and does not present it as the standard ZINC-12K regression
benchmark. ROC-AUC is the primary metric. The pipeline also records PR-AUC, F1,
balanced accuracy, MCC, calibration error, per-sample predictions, training
histories, and both best and final weights.

## Repository contents

- `notebooks/zinc250k_three_models.ipynb`: complete executable experiment and
  analysis workflow;
- `configs/experiment.json`: source-task experiment configuration;
- `configs/downstream.json`: three-seed transfer configuration for BACE, BBBP,
  Tox21, ClinTox, HIV, and SIDER;
- `scripts/preprocess_zinc250k.py`: parallel RDKit preprocessing;
- `scripts/preprocess_downstream.py`: download and DeepChem-compatible scaffold
  preprocessing for the six MoleculeNet classification datasets;
- `scripts/train.py`: single-model training with `torchrun`/DDP support;
- `scripts/train_downstream.py`: training for one downstream
  dataset/model/initialization/seed combination;
- `scripts/run_all_experiments.py`: resource detection and sequential scheduling
  for the three source models;
- `scripts/run_downstream_experiments.py`: pretrained-weight validation and dynamic
  scheduling of 108 downstream runs across available GPUs;
- `scripts/build_report.py`: source-task metric aggregation and plotting;
- `scripts/build_downstream_report.py`: six-dataset main results, per-seed values,
  and standard machine-learning plots;
- `artifacts/`: training logs, weights, predictions, figures, and result tables;
- `external/`: snapshots of the upstream PPGN and GNN+ repositories used for
  implementation provenance;
- `paper_writing copy.md`: current paper manuscript;
- `paper_writing_copy_overleaf/`: LaTeX/Overleaf source and figures synchronized
  with the manuscript;
- `paper_writing_copy_overleaf.zip`: upload-ready Overleaf archive.

If the original CSV is missing, the preprocessing script downloads it from the
official Chemical VAE repository and verifies its MD5 checksum before parsing.
Upstream URLs and pinned commits for external code are listed in
`external/SOURCES.md`.

## Running the experiments

```bash
python scripts/preprocess_zinc250k.py --config configs/experiment.json
CUDA_VISIBLE_DEVICES=4,5 torchrun --standalone --nproc_per_node=2 \
  scripts/train.py --config configs/experiment.json --model fg_ppgn
python scripts/run_all_experiments.py --config configs/experiment.json \
  --devices 4,5
python scripts/build_report.py --config configs/experiment.json

# Automatically select idle GPUs. Completed runs are skipped, and interrupted
# runs resume from last.pt.
python scripts/run_downstream_experiments.py \
  --config configs/downstream.json --devices auto --wait-for-idle-minutes 120

# Alternatively, select GPUs explicitly.
python scripts/run_downstream_experiments.py \
  --config configs/downstream.json --devices 4,5

# When all GPUs are busy, use 12 idle CPU cores for independent runs.
python scripts/run_downstream_experiments.py \
  --config configs/downstream.json --devices cpu:12
```

All training jobs are resumable and load `last.pt` by default when restarted.
Only rank 0 writes result files. During distributed validation, predictions are
deduplicated by their original sample identifiers before metrics are computed.

The downstream matrix contains 6 datasets x 3 models x 2 initializations x 3
seeds, for 108 runs in total. Pretrained conditions load only non-`head.*`
backbone tensors; each downstream classification head is freshly initialized and
then fine-tuned end to end. Scratch conditions use the same architecture, splits,
and optimization settings. Missing labels are masked for Tox21, ClinTox, and
SIDER, and the primary dataset score is the macro-average ROC-AUC across tasks.
The main table is stored in
`artifacts/downstream/six_performance_comparison.csv`, and the 108 best
checkpoints are stored under
`artifacts/downstream/<dataset>/<model>/<initialization>/seed_<seed>/best.pt`.

## Paper package

The Overleaf package uses `main.tex` as its entry point and pdfLaTeX as its
compiler. Its bibliography is embedded in the source, so BibTeX or Biber is not
required. Compile twice to resolve cross-references. See
[`paper_writing_copy_overleaf/README.md`](paper_writing_copy_overleaf/README.md)
for upload instructions.

