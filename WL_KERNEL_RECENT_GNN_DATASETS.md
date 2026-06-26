# WL Kernel Analysis Report: Common Recent GNN Datasets

## Dataset Selection

Recent graph-level GNN papers still commonly mix classic TUDataset graph-classification benchmarks with newer suites such as OGB, LRGB, and Benchmarking GNNs. This run uses ten widely reused TUDataset graph-classification datasets so the existing WL-kernel pipeline can be applied consistently.

References used for dataset choice:
- GIN / classic GNN graph classification benchmark set: https://cs.stanford.edu/people/jure/pubs/gin-iclr19.pdf
- TUDataset collection for graph kernels and graph neural networks: https://chrsmrrs.github.io/datasets/
- Open Graph Benchmark overview: https://snap-stanford.github.io/ogb-web/
- Recent graph-level papers also report OGB/LRGB/ZINC/MNIST/CIFAR10/PATTERN/CLUSTER; see one 2025 example: https://arxiv.org/html/2502.09263
- DD was considered, but excluded from this default batch because only 11 graphs have <=45 nodes and all are from one class, making same-vs-different label analysis invalid under the shared 2-WL configuration.

## Run Configuration

- Datasets requested: MUTAG, PTC_MR, NCI1, PROTEINS, ENZYMES, COLLAB, IMDB-BINARY, IMDB-MULTI, REDDIT-BINARY, REDDIT-MULTI-5K
- Max graphs per dataset: 60
- Class-balanced sampling: yes, then filled from remaining eligible graphs
- Max nodes per selected graph: 45
- 1-WL iterations: h=3
- 2-WL iterations: h=1
- Combined kernel: normalize(0.5 * normalized 1-WL + 0.5 * normalized 2-WL)
- Significance test: Welch two-sample t-test on upper-triangle same-label vs different-label kernel values

## Executive Summary

| Dataset | Graphs Used | Classes | 1-WL Diff | 1-WL p | 2-WL Diff | 2-WL p | Combined Diff | Combined p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MUTAG | 60 | 2 | 0.0101 | 5.72e-10 | 0.0088 | 6.97e-17 | 0.0094 | 4.84e-20 |
| PTC_MR | 60 | 2 | -0.0031 | 6.30e-01 | -0.0025 | 7.56e-01 | -0.0028 | 6.67e-01 |
| NCI1 | 60 | 2 | 0.0036 | 1.04e-01 | -0.0002 | 8.82e-01 | 0.0017 | 2.72e-01 |
| PROTEINS | 60 | 2 | 0.0036 | 5.04e-01 | 0.0219 | 2.82e-02 | 0.0127 | 8.06e-02 |
| ENZYMES | 60 | 6 | 0.0033 | 4.30e-01 | 0.0018 | 6.96e-01 | 0.0025 | 4.85e-01 |
| COLLAB | 60 | 3 | 0.0365 | 4.65e-04 | 0.1060 | 2.17e-13 | 0.0713 | 1.66e-09 |
| IMDB-BINARY | 60 | 2 | 0.0104 | 8.13e-02 | 0.0122 | 1.48e-01 | 0.0113 | 9.58e-02 |
| IMDB-MULTI | 60 | 3 | 0.0155 | 7.69e-02 | 0.0139 | 1.06e-01 | 0.0147 | 7.29e-02 |
| REDDIT-BINARY | 60 | 2 | 0.0559 | 2.29e-28 | 0.0020 | 5.02e-01 | 0.0289 | 1.27e-14 |
| REDDIT-MULTI-5K | 35 | 3 | -0.0057 | 2.35e-01 | -0.0028 | 5.12e-01 | -0.0042 | 2.85e-01 |

---

## Dataset: MUTAG

### Dataset Statistics
- Total graphs in PyG TUDataset: 188
- Graphs used: 60
- Total class distribution: 0:63, 1:125
- Used class distribution: 0:30, 1:30
- Average selected nodes: 17.1
- Graphs skipped by node cap during balanced pass: 0
- Covariance plot: `results/wl_cov_recent_mutag.png`

### Results

#### 1-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 870 |
| Different-Label Pairs | 900 |
| Same-Label Mean K | 0.9251 |
| Different-Label Mean K | 0.9150 |
| Mean Difference | 0.0101 |
| Ratio (same/diff) | 1.0111x |
| Significant (p<0.05) | YES |
| p-value | 5.72e-10 |

#### 2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 870 |
| Different-Label Pairs | 900 |
| Same-Label Mean K | 0.9170 |
| Different-Label Mean K | 0.9082 |
| Mean Difference | 0.0088 |
| Ratio (same/diff) | 1.0097x |
| Significant (p<0.05) | YES |
| p-value | 6.97e-17 |

#### 1-WL+2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 870 |
| Different-Label Pairs | 900 |
| Same-Label Mean K | 0.9210 |
| Different-Label Mean K | 0.9116 |
| Mean Difference | 0.0094 |
| Ratio (same/diff) | 1.0104x |
| Significant (p<0.05) | YES |
| p-value | 4.84e-20 |

### Covariance Matrices

#### 1-WL
```
            0        1
   0    0.923    0.915
   1    0.915    0.933
```

#### 2-WL
```
            0        1
   0    0.924    0.908
   1    0.908    0.915
```

#### 1-WL+2-WL
```
            0        1
   0    0.923    0.912
   1    0.912    0.924
```

---

## Dataset: PTC_MR

### Dataset Statistics
- Total graphs in PyG TUDataset: 344
- Graphs used: 60
- Total class distribution: 0:192, 1:152
- Used class distribution: 0:30, 1:30
- Average selected nodes: 11.7
- Graphs skipped by node cap during balanced pass: 6
- Covariance plot: `results/wl_cov_recent_ptc_mr.png`

### Results

#### 1-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 870 |
| Different-Label Pairs | 900 |
| Same-Label Mean K | 0.7183 |
| Different-Label Mean K | 0.7215 |
| Mean Difference | -0.0031 |
| Ratio (same/diff) | 0.9956x |
| Significant (p<0.05) | NO |
| p-value | 6.30e-01 |

#### 2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 870 |
| Different-Label Pairs | 900 |
| Same-Label Mean K | 0.7372 |
| Different-Label Mean K | 0.7398 |
| Mean Difference | -0.0025 |
| Ratio (same/diff) | 0.9966x |
| Significant (p<0.05) | NO |
| p-value | 7.56e-01 |

#### 1-WL+2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 870 |
| Different-Label Pairs | 900 |
| Same-Label Mean K | 0.7278 |
| Different-Label Mean K | 0.7306 |
| Mean Difference | -0.0028 |
| Ratio (same/diff) | 0.9961x |
| Significant (p<0.05) | NO |
| p-value | 6.67e-01 |

### Covariance Matrices

#### 1-WL
```
            0        1
   0    0.755    0.721
   1    0.721    0.701
```

#### 2-WL
```
            0        1
   0    0.773    0.740
   1    0.740    0.719
```

#### 1-WL+2-WL
```
            0        1
   0    0.764    0.731
   1    0.731    0.710
```

---

## Dataset: NCI1

### Dataset Statistics
- Total graphs in PyG TUDataset: 4110
- Graphs used: 60
- Total class distribution: 0:2053, 1:2057
- Used class distribution: 0:30, 1:30
- Average selected nodes: 28.8
- Graphs skipped by node cap during balanced pass: 412
- Covariance plot: `results/wl_cov_recent_nci1.png`

### Results

#### 1-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 870 |
| Different-Label Pairs | 900 |
| Same-Label Mean K | 0.9183 |
| Different-Label Mean K | 0.9146 |
| Mean Difference | 0.0036 |
| Ratio (same/diff) | 1.0040x |
| Significant (p<0.05) | NO |
| p-value | 1.04e-01 |

#### 2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 870 |
| Different-Label Pairs | 900 |
| Same-Label Mean K | 0.8957 |
| Different-Label Mean K | 0.8959 |
| Mean Difference | -0.0002 |
| Ratio (same/diff) | 0.9998x |
| Significant (p<0.05) | NO |
| p-value | 8.82e-01 |

#### 1-WL+2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 870 |
| Different-Label Pairs | 900 |
| Same-Label Mean K | 0.9070 |
| Different-Label Mean K | 0.9053 |
| Mean Difference | 0.0017 |
| Ratio (same/diff) | 1.0019x |
| Significant (p<0.05) | NO |
| p-value | 2.72e-01 |

### Covariance Matrices

#### 1-WL
```
            0        1
   0    0.936    0.915
   1    0.915    0.906
```

#### 2-WL
```
            0        1
   0    0.901    0.896
   1    0.896    0.898
```

#### 1-WL+2-WL
```
            0        1
   0    0.918    0.905
   1    0.905    0.902
```

---

## Dataset: PROTEINS

### Dataset Statistics
- Total graphs in PyG TUDataset: 1113
- Graphs used: 60
- Total class distribution: 0:663, 1:450
- Used class distribution: 0:30, 1:30
- Average selected nodes: 20.0
- Graphs skipped by node cap during balanced pass: 277
- Covariance plot: `results/wl_cov_recent_proteins.png`

### Results

#### 1-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 870 |
| Different-Label Pairs | 900 |
| Same-Label Mean K | 0.8031 |
| Different-Label Mean K | 0.7995 |
| Mean Difference | 0.0036 |
| Ratio (same/diff) | 1.0045x |
| Significant (p<0.05) | NO |
| p-value | 5.04e-01 |

#### 2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 870 |
| Different-Label Pairs | 900 |
| Same-Label Mean K | 0.7811 |
| Different-Label Mean K | 0.7592 |
| Mean Difference | 0.0219 |
| Ratio (same/diff) | 1.0288x |
| Significant (p<0.05) | YES |
| p-value | 2.82e-02 |

#### 1-WL+2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 870 |
| Different-Label Pairs | 900 |
| Same-Label Mean K | 0.7921 |
| Different-Label Mean K | 0.7794 |
| Mean Difference | 0.0127 |
| Ratio (same/diff) | 1.0163x |
| Significant (p<0.05) | NO |
| p-value | 8.06e-02 |

### Covariance Matrices

#### 1-WL
```
            0        1
   0    0.857    0.800
   1    0.800    0.762
```

#### 2-WL
```
            0        1
   0    0.861    0.759
   1    0.759    0.716
```

#### 1-WL+2-WL
```
            0        1
   0    0.859    0.779
   1    0.779    0.739
```

---

## Dataset: ENZYMES

### Dataset Statistics
- Total graphs in PyG TUDataset: 600
- Graphs used: 60
- Total class distribution: 0:100, 1:100, 2:100, 3:100, 4:100, 5:100
- Used class distribution: 0:10, 1:10, 2:10, 3:10, 4:10, 5:10
- Average selected nodes: 31.4
- Graphs skipped by node cap during balanced pass: 86
- Covariance plot: `results/wl_cov_recent_enzymes.png`

### Results

#### 1-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 270 |
| Different-Label Pairs | 1500 |
| Same-Label Mean K | 0.8809 |
| Different-Label Mean K | 0.8776 |
| Mean Difference | 0.0033 |
| Ratio (same/diff) | 1.0038x |
| Significant (p<0.05) | NO |
| p-value | 4.30e-01 |

#### 2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 270 |
| Different-Label Pairs | 1500 |
| Same-Label Mean K | 0.9007 |
| Different-Label Mean K | 0.8990 |
| Mean Difference | 0.0018 |
| Ratio (same/diff) | 1.0020x |
| Significant (p<0.05) | NO |
| p-value | 6.96e-01 |

#### 1-WL+2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 270 |
| Different-Label Pairs | 1500 |
| Same-Label Mean K | 0.8908 |
| Different-Label Mean K | 0.8883 |
| Mean Difference | 0.0025 |
| Ratio (same/diff) | 1.0028x |
| Significant (p<0.05) | NO |
| p-value | 4.85e-01 |

### Covariance Matrices

#### 1-WL
```
            0        1        2        3        4        5
   0    0.920    0.876    0.897    0.913    0.877    0.883
   1    0.876    0.864    0.872    0.873    0.853    0.855
   2    0.897    0.872    0.905    0.900    0.877    0.872
   3    0.913    0.873    0.900    0.926    0.883    0.881
   4    0.877    0.853    0.877    0.883    0.869    0.851
   5    0.883    0.855    0.872    0.881    0.851    0.872
```

#### 2-WL
```
            0        1        2        3        4        5
   0    0.926    0.908    0.919    0.917    0.894    0.877
   1    0.908    0.916    0.921    0.914    0.893    0.880
   2    0.919    0.921    0.936    0.927    0.902    0.891
   3    0.917    0.914    0.927    0.936    0.896    0.880
   4    0.894    0.893    0.902    0.896    0.885    0.865
   5    0.877    0.880    0.891    0.880    0.865    0.863
```

#### 1-WL+2-WL
```
            0        1        2        3        4        5
   0    0.923    0.892    0.908    0.915    0.886    0.880
   1    0.892    0.890    0.896    0.893    0.873    0.868
   2    0.908    0.896    0.921    0.913    0.890    0.881
   3    0.915    0.893    0.913    0.931    0.890    0.881
   4    0.886    0.873    0.890    0.890    0.877    0.858
   5    0.880    0.868    0.881    0.881    0.858    0.868
```

---

## Dataset: COLLAB

### Dataset Statistics
- Total graphs in PyG TUDataset: 5000
- Graphs used: 60
- Total class distribution: 0:2600, 1:775, 2:1625
- Used class distribution: 0:20, 1:20, 2:20
- Average selected nodes: 37.1
- Graphs skipped by node cap during balanced pass: 3152
- Covariance plot: `results/wl_cov_recent_collab.png`

### Results

#### 1-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 570 |
| Different-Label Pairs | 1200 |
| Same-Label Mean K | 0.6408 |
| Different-Label Mean K | 0.6043 |
| Mean Difference | 0.0365 |
| Ratio (same/diff) | 1.0604x |
| Significant (p<0.05) | YES |
| p-value | 4.65e-04 |

#### 2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 570 |
| Different-Label Pairs | 1200 |
| Same-Label Mean K | 0.7149 |
| Different-Label Mean K | 0.6089 |
| Mean Difference | 0.1060 |
| Ratio (same/diff) | 1.1741x |
| Significant (p<0.05) | YES |
| p-value | 2.17e-13 |

#### 1-WL+2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 570 |
| Different-Label Pairs | 1200 |
| Same-Label Mean K | 0.6779 |
| Different-Label Mean K | 0.6066 |
| Mean Difference | 0.0713 |
| Ratio (same/diff) | 1.1175x |
| Significant (p<0.05) | YES |
| p-value | 1.66e-09 |

### Covariance Matrices

#### 1-WL
```
            0        1        2
   0    0.614    0.692    0.518
   1    0.692    0.830    0.603
   2    0.518    0.603    0.533
```

#### 2-WL
```
            0        1        2
   0    0.716    0.713    0.574
   1    0.713    0.950    0.540
   2    0.574    0.540    0.522
```

#### 1-WL+2-WL
```
            0        1        2
   0    0.665    0.702    0.546
   1    0.702    0.890    0.571
   2    0.546    0.571    0.527
```

---

## Dataset: IMDB-BINARY

### Dataset Statistics
- Total graphs in PyG TUDataset: 1000
- Graphs used: 60
- Total class distribution: 0:500, 1:500
- Used class distribution: 0:30, 1:30
- Average selected nodes: 17.4
- Graphs skipped by node cap during balanced pass: 24
- Covariance plot: `results/wl_cov_recent_imdb_binary.png`

### Results

#### 1-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 870 |
| Different-Label Pairs | 900 |
| Same-Label Mean K | 0.5114 |
| Different-Label Mean K | 0.5011 |
| Mean Difference | 0.0104 |
| Ratio (same/diff) | 1.0207x |
| Significant (p<0.05) | NO |
| p-value | 8.13e-02 |

#### 2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 870 |
| Different-Label Pairs | 900 |
| Same-Label Mean K | 0.6837 |
| Different-Label Mean K | 0.6715 |
| Mean Difference | 0.0122 |
| Ratio (same/diff) | 1.0181x |
| Significant (p<0.05) | NO |
| p-value | 1.48e-01 |

#### 1-WL+2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 870 |
| Different-Label Pairs | 900 |
| Same-Label Mean K | 0.5976 |
| Different-Label Mean K | 0.5863 |
| Mean Difference | 0.0113 |
| Ratio (same/diff) | 1.0192x |
| Significant (p<0.05) | NO |
| p-value | 9.58e-02 |

### Covariance Matrices

#### 1-WL
```
            0        1
   0    0.498    0.501
   1    0.501    0.557
```

#### 2-WL
```
            0        1
   0    0.651    0.672
   1    0.672    0.737
```

#### 1-WL+2-WL
```
            0        1
   0    0.575    0.586
   1    0.586    0.647
```

---

## Dataset: IMDB-MULTI

### Dataset Statistics
- Total graphs in PyG TUDataset: 1500
- Graphs used: 60
- Total class distribution: 0:500, 1:500, 2:500
- Used class distribution: 0:20, 1:20, 2:20
- Average selected nodes: 12.9
- Graphs skipped by node cap during balanced pass: 20
- Covariance plot: `results/wl_cov_recent_imdb_multi.png`

### Results

#### 1-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 570 |
| Different-Label Pairs | 1200 |
| Same-Label Mean K | 0.4262 |
| Different-Label Mean K | 0.4107 |
| Mean Difference | 0.0155 |
| Ratio (same/diff) | 1.0378x |
| Significant (p<0.05) | NO |
| p-value | 7.69e-02 |

#### 2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 570 |
| Different-Label Pairs | 1200 |
| Same-Label Mean K | 0.5838 |
| Different-Label Mean K | 0.5700 |
| Mean Difference | 0.0139 |
| Ratio (same/diff) | 1.0244x |
| Significant (p<0.05) | NO |
| p-value | 1.06e-01 |

#### 1-WL+2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 570 |
| Different-Label Pairs | 1200 |
| Same-Label Mean K | 0.5050 |
| Different-Label Mean K | 0.4903 |
| Mean Difference | 0.0147 |
| Ratio (same/diff) | 1.0300x |
| Significant (p<0.05) | NO |
| p-value | 7.29e-02 |

### Covariance Matrices

#### 1-WL
```
            0        1        2
   0    0.434    0.406    0.397
   1    0.406    0.463    0.429
   2    0.397    0.429    0.467
```

#### 2-WL
```
            0        1        2
   0    0.604    0.545    0.582
   1    0.545    0.566    0.582
   2    0.582    0.582    0.644
```

#### 1-WL+2-WL
```
            0        1        2
   0    0.519    0.476    0.490
   1    0.476    0.515    0.506
   2    0.490    0.506    0.556
```

---

## Dataset: REDDIT-BINARY

### Dataset Statistics
- Total graphs in PyG TUDataset: 2000
- Graphs used: 60
- Total class distribution: 0:1000, 1:1000
- Used class distribution: 0:30, 1:30
- Average selected nodes: 30.6
- Graphs skipped by node cap during balanced pass: 1744
- Covariance plot: `results/wl_cov_recent_reddit_binary.png`

### Results

#### 1-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 870 |
| Different-Label Pairs | 900 |
| Same-Label Mean K | 0.7243 |
| Different-Label Mean K | 0.6685 |
| Mean Difference | 0.0559 |
| Ratio (same/diff) | 1.0836x |
| Significant (p<0.05) | YES |
| p-value | 2.29e-28 |

#### 2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 870 |
| Different-Label Pairs | 900 |
| Same-Label Mean K | 0.8437 |
| Different-Label Mean K | 0.8417 |
| Mean Difference | 0.0020 |
| Ratio (same/diff) | 1.0024x |
| Significant (p<0.05) | NO |
| p-value | 5.02e-01 |

#### 1-WL+2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 870 |
| Different-Label Pairs | 900 |
| Same-Label Mean K | 0.7840 |
| Different-Label Mean K | 0.7551 |
| Mean Difference | 0.0289 |
| Ratio (same/diff) | 1.0383x |
| Significant (p<0.05) | YES |
| p-value | 1.27e-14 |

### Covariance Matrices

#### 1-WL
```
            0        1
   0    0.662    0.668
   1    0.668    0.805
```

#### 2-WL
```
            0        1
   0    0.837    0.842
   1    0.842    0.861
```

#### 1-WL+2-WL
```
            0        1
   0    0.750    0.755
   1    0.755    0.833
```

---

## Dataset: REDDIT-MULTI-5K

### Dataset Statistics
- Total graphs in PyG TUDataset: 4999
- Graphs used: 35
- Total class distribution: 0:1000, 1:1000, 2:1000, 3:1000, 4:999
- Used class distribution: 2:6, 3:22, 4:7
- Average selected nodes: 38.5
- Graphs skipped by node cap during balanced pass: 4964
- Covariance plot: `results/wl_cov_recent_reddit_multi_5k.png`

### Results

#### 1-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 267 |
| Different-Label Pairs | 328 |
| Same-Label Mean K | 0.7076 |
| Different-Label Mean K | 0.7133 |
| Mean Difference | -0.0057 |
| Ratio (same/diff) | 0.9920x |
| Significant (p<0.05) | NO |
| p-value | 2.35e-01 |

#### 2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 267 |
| Different-Label Pairs | 328 |
| Same-Label Mean K | 0.8169 |
| Different-Label Mean K | 0.8197 |
| Mean Difference | -0.0028 |
| Ratio (same/diff) | 0.9966x |
| Significant (p<0.05) | NO |
| p-value | 5.12e-01 |

#### 1-WL+2-WL Kernel
| Metric | Value |
|---|---:|
| Same-Label Pairs | 267 |
| Different-Label Pairs | 328 |
| Same-Label Mean K | 0.7623 |
| Different-Label Mean K | 0.7665 |
| Mean Difference | -0.0042 |
| Ratio (same/diff) | 0.9945x |
| Significant (p<0.05) | NO |
| p-value | 2.85e-01 |

### Covariance Matrices

#### 1-WL
```
            2        3        4
   2    0.793    0.726    0.716
   3    0.726    0.718    0.702
   4    0.716    0.702    0.752
```

#### 2-WL
```
            2        3        4
   2    0.879    0.820    0.817
   3    0.820    0.823    0.820
   4    0.817    0.820    0.841
```

#### 1-WL+2-WL
```
            2        3        4
   2    0.836    0.773    0.767
   3    0.773    0.770    0.761
   4    0.767    0.761    0.797
```

---
