# Context-Aware WL Experiments

This directory is an isolated implementation of the context-aware WL matching
idea. It does not modify or overwrite the original `scripts/` training files.

## Idea

The original soft WL matching learns one embedding per WL color from same-graph
co-occurrence. This isolated version makes the color representation depend on
the graph where the color appears:

```text
z_{c,G} = normalize(e_c + lambda * context_{G,-c} + rho * scalar_features(c,G))
K(G,H) = < sum_c w_G(c) z_{c,G}, sum_d w_H(d) z_{d,H} >
```

The context currently includes:

- other WL colors in the same graph, represented through the base color vectors;
- WL round/order through the `(round, color)` key;
- color count, graph-local proportion, graph mass, and IDF-like global rarity;
- optional blending with the old co-occurrence soft matching kernel.

## Default Small3 Preset

The runner uses the three smallest local TUDataset benchmarks:

| Dataset | Encoder | h1 | h2 | Mask |
|---|---|---:|---:|---|
| MUTAG | DGCNN | 2 | 4 | `[0, 2, 3]` |
| PTC_MR | GIN | 1 | 1 | `[1, 2, 4, 5, 6, 10, 11, 12, 14]` |
| BZR | GIN | 6 | 5 | `[7, 10, 32, 50]` |

## Variants

- `ca_random_graph`: context-aware graph-color embeddings with random base color vectors.
- `ca_cooccur_graph`: context-aware graph-color embeddings using old co-occurrence-trained base vectors.
- `ca_tfidf_cooccur`: co-occurrence base plus stronger graph context and TF-IDF-style color weighting.
- `ca_cooccur_blend`: context-aware kernel blended with the original co-occurrence soft matching kernel.

## Run

Smoke test:

```bash
.venv/bin/python context_aware_wl/run_context_aware_small3.py \
  --datasets MUTAG \
  --variants ca_random_graph \
  --epochs 1 \
  --cv-folds 2 \
  --run-name smoke
```

Full default run:

```bash
.venv/bin/python context_aware_wl/run_context_aware_small3.py \
  --run-name small3_context_aware_full
```

Outputs are written under `context_aware_wl/runs/<run-name>/`.

## Reporting Standard

Every performance report for this directory should include a baseline
comparison table. At minimum compare against:

- direct-sum graph embedding or the closest ablation;
- context-aware WL-SVM;
- best context-aware GNN / negative-augmentation result available locally;
- best non-context baseline recorded in the repo;
- previous WLCL best;
- best same-protocol classic GNN baseline.

Keep both a Markdown comparison and a machine-readable CSV when possible.
