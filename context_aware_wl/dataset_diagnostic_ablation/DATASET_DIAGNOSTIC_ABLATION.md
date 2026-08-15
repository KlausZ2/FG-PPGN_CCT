# Dataset Diagnostic Ablation

This diagnostic uses only low-order, human-interpretable graph features. In each rotating five-fold split, hyperparameters are selected on validation data, preprocessing is fit on training data, and the held-out test fold is evaluated once.

Seed: `20260809`; folds: `5`.

## Dataset statistics in the actual PyG inputs

| Dataset | Graphs/classes | Class counts | Nodes avg [min,max] | Edges avg [min,max] | Mean degree | Density | Components | Cycle rank | Clustering |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| MUTAG | 188/2 | 0:63, 1:125 | 17.93 [10,28] | 19.79 [10,33] | 2.19 | 0.138 | 1.00 | 2.86 | 0.000 |
| PTC_MR | 344/2 | 0:192, 1:152 | 14.29 [2,64] | 14.69 [1,71] | 1.98 | 0.214 | 1.00 | 1.40 | 0.010 |
| ENZYMES | 600/6 | 0:100, 1:100, 2:100, 3:100, 4:100, 5:100 | 32.63 [2,126] | 62.14 [1,149] | 3.86 | 0.160 | 1.24 | 30.75 | 0.453 |
| IMDB-BINARY | 1000/2 | 0:500, 1:500 | 19.77 [12,136] | 96.53 [26,1249] | 8.89 | 0.521 | 1.00 | 77.76 | 0.947 |
| BZR | 405/2 | 0:319, 1:86 | 35.75 [13,57] | 38.36 [13,60] | 2.15 | 0.065 | 1.00 | 3.61 | 0.000 |
| COX2 | 467/2 | 0:365, 1:102 | 41.22 [32,56] | 43.45 [34,59] | 2.11 | 0.053 | 1.00 | 3.22 | 0.001 |
| DHFR | 756/2 | 0:295, 1:461 | 42.43 [20,71] | 44.54 [21,73] | 2.10 | 0.054 | 1.00 | 3.12 | 0.000 |

## Nested-CV feature ablation

`all_simple` concatenates structure, degree histogram, node-label composition, and edge-label composition when present. Values are accuracy mean +/- population std over the five outer folds.

| Dataset | Majority | Structure | Degree hist | Node-label hist | Edge-label hist | All simple |
|---|---:|---:|---:|---:|---:|---:|
| MUTAG | 0.6649 | 0.8624 +/- 0.0726 | 0.8087 +/- 0.0557 | 0.7559 +/- 0.0459 | 0.6866 +/- 0.0425 | 0.8836 +/- 0.0609 |
| PTC_MR | 0.5581 | 0.5612 +/- 0.0407 | 0.5641 +/- 0.0223 | 0.5987 +/- 0.0128 | 0.4941 +/- 0.0765 | 0.5961 +/- 0.0469 |
| ENZYMES | 0.1667 | 0.3583 +/- 0.0346 | 0.2517 +/- 0.0162 | 0.2917 +/- 0.0118 | n/a | 0.4167 +/- 0.0298 |
| IMDB-BINARY | 0.5000 | 0.7210 +/- 0.0244 | 0.6580 +/- 0.0406 | n/a | n/a | 0.7160 +/- 0.0389 |
| BZR | 0.7877 | 0.8519 +/- 0.0168 | 0.8050 +/- 0.0113 | 0.8000 +/- 0.0137 | n/a | 0.8590 +/- 0.0456 |
| COX2 | 0.7816 | 0.7816 +/- 0.0041 | 0.7709 +/- 0.0114 | 0.7967 +/- 0.0181 | n/a | 0.8052 +/- 0.0331 |
| DHFR | 0.6098 | 0.6044 +/- 0.0254 | 0.6772 +/- 0.0331 | 0.6614 +/- 0.0197 | n/a | 0.7288 +/- 0.0463 |

## Interpretation boundary

These rows quantify how much signal a low-capacity classifier can extract from coarse statistics. They do not isolate the causal contribution of context-aware WL, and a weak simple baseline does not prove that a high-order model learned the intended motif. Conversely, a strong simple baseline warns that graph size/composition confounding may explain part of a model's score.

Class-conditional statistics, selected models, and per-fold scores are in the companion CSV/JSON files.
