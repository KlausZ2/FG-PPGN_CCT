# WL Kernel Analysis Report: Common Recent GNN Datasets

## Dataset Selection

Recent graph-level GNN papers still commonly mix classic TUDataset graph-classification benchmarks with newer suites such as OGB, LRGB, and Benchmarking GNNs. This run uses selected TUDataset graph-classification datasets so the existing WL-kernel pipeline can be applied consistently.

References used for dataset choice:
- GIN / classic GNN graph classification benchmark set: https://cs.stanford.edu/people/jure/pubs/gin-iclr19.pdf
- TUDataset collection for graph kernels and graph neural networks: https://chrsmrrs.github.io/datasets/
- Open Graph Benchmark overview: https://snap-stanford.github.io/ogb-web/
- Recent graph-level papers also report OGB/LRGB/ZINC/MNIST/CIFAR10/PATTERN/CLUSTER; see one 2025 example: https://arxiv.org/html/2502.09263
- DD was considered, but excluded from this default batch because only 11 graphs have <=45 nodes and all are from one class, making same-vs-different label analysis invalid under the shared 2-WL configuration.

## Run Configuration

- Datasets requested: MUTAG, PTC_MR, IMDB-BINARY, IMDB-MULTI
- Max graphs per dataset: 36
- Class-balanced sampling: yes, then filled from remaining eligible graphs
- Max nodes per selected graph: 18
- 1-WL iterations: h=3
- 2-WL iterations: h=1
- 3-WL included: yes
- 3-WL iterations: h=1
- Combined kernel: normalize(mean of included normalized WL kernels)
- Significance test: Welch two-sample t-test on upper-triangle same-label vs different-label kernel values

## Executive Summary

| Dataset | Graphs Used | Classes | 1-WL Diff | 1-WL p | 2-WL Diff | 2-WL p | 3-WL Diff | 3-WL p | 1-WL+2-WL+3-WL Diff | 1-WL+2-WL+3-WL p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MUTAG | 36 | 2 | 0.0051 | 7.30e-02 | 0.0143 | 2.76e-09 | 0.0077 | 3.09e-15 | 0.0090 | 3.74e-09 |
| PTC_MR | 36 | 2 | -0.0079 | 4.70e-01 | -0.0023 | 8.33e-01 | -0.0021 | 9.26e-01 | -0.0041 | 7.64e-01 |
| IMDB-BINARY | 36 | 2 | 0.0156 | 1.46e-01 | 0.0174 | 1.66e-01 | 0.0389 | 1.31e-02 | 0.0239 | 5.10e-02 |
| IMDB-MULTI | 36 | 3 | 0.0146 | 3.78e-01 | 0.0058 | 6.81e-01 | 0.0083 | 6.24e-01 | 0.0096 | 5.28e-01 |

---

## Dataset: MUTAG

### Dataset Statistics
- Total graphs in PyG TUDataset: 188
- Graphs used: 36
- Total class distribution: 0:63, 1:125
- Used class distribution: 0:18, 1:18
- Average selected nodes: 14.1
- Graphs skipped by node cap during balanced pass: 90
- Covariance plot: `results/wl_cov_small_3wl_mutag.png`

### Results

#### 1-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 306 |
| Different-Label Pairs | 324 |
| Same-Label Mean K | 0.9290 |
| Different-Label Mean K | 0.9239 |
| Mean Difference | 0.0051 |
| Ratio (same/diff) | 1.0055x |
| Significant (p<0.05) | NO |
| p-value | 7.30e-02 |

#### 2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 306 |
| Different-Label Pairs | 324 |
| Same-Label Mean K | 0.9293 |
| Different-Label Mean K | 0.9149 |
| Mean Difference | 0.0143 |
| Ratio (same/diff) | 1.0157x |
| Significant (p<0.05) | YES |
| p-value | 2.76e-09 |

#### 3-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 306 |
| Different-Label Pairs | 324 |
| Same-Label Mean K | 0.9771 |
| Different-Label Mean K | 0.9694 |
| Mean Difference | 0.0077 |
| Ratio (same/diff) | 1.0079x |
| Significant (p<0.05) | YES |
| p-value | 3.09e-15 |

#### 1-WL+2-WL+3-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 306 |
| Different-Label Pairs | 324 |
| Same-Label Mean K | 0.9451 |
| Different-Label Mean K | 0.9361 |
| Mean Difference | 0.0090 |
| Ratio (same/diff) | 1.0096x |
| Significant (p<0.05) | YES |
| p-value | 3.74e-09 |

### Covariance Matrices

#### 1-WL
```
            0        1
   0    0.922    0.924
   1    0.924    0.944
```

#### 2-WL
```
            0        1
   0    0.933    0.915
   1    0.915    0.933
```

#### 3-WL
```
            0        1
   0    0.978    0.969
   1    0.969    0.979
```

#### 1-WL+2-WL+3-WL
```
            0        1
   0    0.944    0.936
   1    0.936    0.952
```

---

## Dataset: PTC_MR

### Dataset Statistics
- Total graphs in PyG TUDataset: 344
- Graphs used: 36
- Total class distribution: 0:192, 1:152
- Used class distribution: 0:18, 1:18
- Average selected nodes: 10.2
- Graphs skipped by node cap during balanced pass: 85
- Covariance plot: `results/wl_cov_small_3wl_ptc_mr.png`

### Results

#### 1-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 306 |
| Different-Label Pairs | 324 |
| Same-Label Mean K | 0.7350 |
| Different-Label Mean K | 0.7429 |
| Mean Difference | -0.0079 |
| Ratio (same/diff) | 0.9894x |
| Significant (p<0.05) | NO |
| p-value | 4.70e-01 |

#### 2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 306 |
| Different-Label Pairs | 324 |
| Same-Label Mean K | 0.7735 |
| Different-Label Mean K | 0.7758 |
| Mean Difference | -0.0023 |
| Ratio (same/diff) | 0.9971x |
| Significant (p<0.05) | NO |
| p-value | 8.33e-01 |

#### 3-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 306 |
| Different-Label Pairs | 324 |
| Same-Label Mean K | 0.6739 |
| Different-Label Mean K | 0.6760 |
| Mean Difference | -0.0021 |
| Ratio (same/diff) | 0.9970x |
| Significant (p<0.05) | NO |
| p-value | 9.26e-01 |

#### 1-WL+2-WL+3-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 306 |
| Different-Label Pairs | 324 |
| Same-Label Mean K | 0.7275 |
| Different-Label Mean K | 0.7316 |
| Mean Difference | -0.0041 |
| Ratio (same/diff) | 0.9944x |
| Significant (p<0.05) | NO |
| p-value | 7.64e-01 |

### Covariance Matrices

#### 1-WL
```
            0        1
   0    0.778    0.743
   1    0.743    0.721
```

#### 2-WL
```
            0        1
   0    0.815    0.776
   1    0.776    0.758
```

#### 3-WL
```
            0        1
   0    0.735    0.676
   1    0.676    0.649
```

#### 1-WL+2-WL+3-WL
```
            0        1
   0    0.776    0.732
   1    0.732    0.709
```

---

## Dataset: IMDB-BINARY

### Dataset Statistics
- Total graphs in PyG TUDataset: 1000
- Graphs used: 36
- Total class distribution: 0:500, 1:500
- Used class distribution: 0:18, 1:18
- Average selected nodes: 13.7
- Graphs skipped by node cap during balanced pass: 394
- Covariance plot: `results/wl_cov_small_3wl_imdb_binary.png`

### Results

#### 1-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 306 |
| Different-Label Pairs | 324 |
| Same-Label Mean K | 0.4624 |
| Different-Label Mean K | 0.4468 |
| Mean Difference | 0.0156 |
| Ratio (same/diff) | 1.0348x |
| Significant (p<0.05) | NO |
| p-value | 1.46e-01 |

#### 2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 306 |
| Different-Label Pairs | 324 |
| Same-Label Mean K | 0.6545 |
| Different-Label Mean K | 0.6372 |
| Mean Difference | 0.0174 |
| Ratio (same/diff) | 1.0273x |
| Significant (p<0.05) | NO |
| p-value | 1.66e-01 |

#### 3-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 306 |
| Different-Label Pairs | 324 |
| Same-Label Mean K | 0.5773 |
| Different-Label Mean K | 0.5384 |
| Mean Difference | 0.0389 |
| Ratio (same/diff) | 1.0723x |
| Significant (p<0.05) | YES |
| p-value | 1.31e-02 |

#### 1-WL+2-WL+3-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 306 |
| Different-Label Pairs | 324 |
| Same-Label Mean K | 0.5647 |
| Different-Label Mean K | 0.5408 |
| Mean Difference | 0.0239 |
| Ratio (same/diff) | 1.0443x |
| Significant (p<0.05) | NO |
| p-value | 5.10e-02 |

### Covariance Matrices

#### 1-WL
```
            0        1
   0    0.472    0.447
   1    0.447    0.513
```

#### 2-WL
```
            0        1
   0    0.662    0.637
   1    0.637    0.686
```

#### 3-WL
```
            0        1
   0    0.594    0.538
   1    0.538    0.607
```

#### 1-WL+2-WL+3-WL
```
            0        1
   0    0.576    0.541
   1    0.541    0.602
```

---

## Dataset: IMDB-MULTI

### Dataset Statistics
- Total graphs in PyG TUDataset: 1500
- Graphs used: 36
- Total class distribution: 0:500, 1:500, 2:500
- Used class distribution: 0:12, 1:12, 2:12
- Average selected nodes: 10.2
- Graphs skipped by node cap during balanced pass: 226
- Covariance plot: `results/wl_cov_small_3wl_imdb_multi.png`

### Results

#### 1-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 198 |
| Different-Label Pairs | 432 |
| Same-Label Mean K | 0.3987 |
| Different-Label Mean K | 0.3841 |
| Mean Difference | 0.0146 |
| Ratio (same/diff) | 1.0379x |
| Significant (p<0.05) | NO |
| p-value | 3.78e-01 |

#### 2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 198 |
| Different-Label Pairs | 432 |
| Same-Label Mean K | 0.5543 |
| Different-Label Mean K | 0.5485 |
| Mean Difference | 0.0058 |
| Ratio (same/diff) | 1.0106x |
| Significant (p<0.05) | NO |
| p-value | 6.81e-01 |

#### 3-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 198 |
| Different-Label Pairs | 432 |
| Same-Label Mean K | 0.4884 |
| Different-Label Mean K | 0.4801 |
| Mean Difference | 0.0083 |
| Ratio (same/diff) | 1.0172x |
| Significant (p<0.05) | NO |
| p-value | 6.24e-01 |

#### 1-WL+2-WL+3-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 198 |
| Different-Label Pairs | 432 |
| Same-Label Mean K | 0.4805 |
| Different-Label Mean K | 0.4709 |
| Mean Difference | 0.0096 |
| Ratio (same/diff) | 1.0203x |
| Significant (p<0.05) | NO |
| p-value | 5.28e-01 |

### Covariance Matrices

#### 1-WL
```
            0        1        2
   0    0.395    0.377    0.381
   1    0.377    0.454    0.394
   2    0.381    0.394    0.497
```

#### 2-WL
```
            0        1        2
   0    0.541    0.535    0.550
   1    0.535    0.583    0.560
   2    0.550    0.560    0.650
```

#### 3-WL
```
            0        1        2
   0    0.471    0.465    0.484
   1    0.465    0.515    0.491
   2    0.484    0.491    0.607
```

#### 1-WL+2-WL+3-WL
```
            0        1        2
   0    0.469    0.459    0.472
   1    0.459    0.518    0.482
   2    0.472    0.482    0.585
```

---
