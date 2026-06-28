# Continuous WL Kernel Experiment

## Idea

The existing exact WL kernels compress a unit signature with a dictionary key: two signatures share a color only when the current color and the whole replacement/neighborhood multiset are exactly identical. This experiment keeps the old code intact and adds a continuous variant.

The continuous version represents each unit by random Fourier features of a numeric signature. For 1-WL the signature is `[self, sum(neighbor units)]`. For 2-WL the signature is `[self pair, left replacement sum, right replacement sum, elementwise-product replacement sketch]`. For 3-WL the unit is an ordered triple, initialized by equality and adjacency bits, then updated from the three replacement means plus a diagonal third-order replacement sketch. Graph features are sums of unit features over all iterations, and the graph kernel is the dot product of those explicit features, normalized to unit diagonal.

This is a reasonable prototype because near-matching multisets can receive partial similarity instead of collapsing to unrelated color ids. It is also feasible for MUTAG and PTC_MR because the largest selected graph has only tens of nodes. The tradeoff is that this is no longer an exact WL color refinement/isomorphism test; it introduces bandwidth, random-feature dimension, and seed hyperparameters.

## Configuration

- Datasets: MUTAG, PTC_MR
- Max graphs: all
- Max nodes: none
- 1-WL iterations: h=3
- 2-WL iterations: h=1
- 3-WL included: yes
- 3-WL iterations: h=3
- 1/2-WL random Fourier feature dimension: 64
- 3-WL random Fourier feature dimension: 16
- RBF sigma / diagonal update scale: 1.0
- Seed: 13
- Exact WL baseline included: yes
- Exact 3-WL baseline included: yes

## Summary

| Dataset | Graphs | Labels | Exact 1-WL Diff | Exact 1-WL p | C-1-WL Diff | C-1-WL p | Exact 2-WL Diff | Exact 2-WL p | C-2-WL Diff | C-2-WL p | Exact 1+2-WL Diff | Exact 1+2-WL p | C-1+2-WL Diff | C-1+2-WL p | Exact 3-WL Diff | Exact 3-WL p | Exact 1+2+3-WL Diff | Exact 1+2+3-WL p | C-3-WL Diff | C-3-WL p | C-1+2+3-WL Diff | C-1+2+3-WL p |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MUTAG | 188 | 0:63, 1:125 | 0.0134 | 3.36e-144 | 0.0147 | 4.52e-153 | 0.0062 | 6.47e-77 | 0.0050 | 3.60e-41 | 0.0098 | 9.86e-190 | 0.0098 | 7.98e-168 | 0.0155 | <1e-308 | 0.0117 | <1e-308 | 0.0006 | <1e-308 | 0.0068 | 7.10e-177 |
| PTC_MR | 344 | 0:192, 1:152 | 0.0065 | 3.30e-11 | 0.0066 | 1.26e-10 | 0.0080 | 1.74e-14 | 0.0057 | 1.53e-08 | 0.0072 | 2.54e-15 | 0.0062 | 2.22e-12 | 0.0185 | 1.47e-16 | 0.0110 | 4.67e-17 | 0.0005 | 9.87e-10 | 0.0043 | 1.49e-12 |

---

## Dataset: MUTAG

- Total graphs in PyG TUDataset: 188
- Graphs used: 188
- Used label distribution: 0:63, 1:125
- Average selected nodes: 17.9
- Max selected nodes: 28
- Saved kernels: `results\continuous_wl_h3_exact_mutag.npz`
- Covariance plot: `results\continuous_wl_cov_h3_exact_mutag.png`

### Same-vs-Different Label Statistics

| Kernel | Same Mean | Diff Mean | Mean Diff | Ratio | p-value |
|---|---:|---:|---:|---:|---:|
| Exact 1-WL | 0.9297 | 0.9162 | 0.0134 | 1.0146 | 3.36e-144 |
| C-1-WL | 0.9269 | 0.9122 | 0.0147 | 1.0161 | 4.52e-153 |
| Exact 2-WL | 0.9150 | 0.9087 | 0.0062 | 1.0068 | 6.47e-77 |
| C-2-WL | 0.9380 | 0.9330 | 0.0050 | 1.0054 | 3.60e-41 |
| Exact 1+2-WL | 0.9223 | 0.9125 | 0.0098 | 1.0107 | 9.86e-190 |
| C-1+2-WL | 0.9324 | 0.9226 | 0.0098 | 1.0107 | 7.98e-168 |
| Exact 3-WL | 0.9701 | 0.9546 | 0.0155 | 1.0162 | <1e-308 |
| Exact 1+2+3-WL | 0.9383 | 0.9265 | 0.0117 | 1.0126 | <1e-308 |
| C-3-WL | 0.9996 | 0.9990 | 0.0006 | 1.0006 | <1e-308 |
| C-1+2+3-WL | 0.9548 | 0.9481 | 0.0068 | 1.0071 | 7.10e-177 |

### Covariance Matrices

#### Exact 1-WL
```text
            0        1
   0    0.922    0.916
   1    0.916    0.933
```

#### C-1-WL
```text
            0        1
   0    0.917    0.912
   1    0.912    0.930
```

#### Exact 2-WL
```text
            0        1
   0    0.923    0.909
   1    0.909    0.914
```

#### C-2-WL
```text
            0        1
   0    0.945    0.933
   1    0.933    0.937
```

#### Exact 1+2-WL
```text
            0        1
   0    0.922    0.912
   1    0.912    0.923
```

#### C-1+2-WL
```text
            0        1
   0    0.931    0.923
   1    0.923    0.934
```

#### Exact 3-WL
```text
            0        1
   0    0.962    0.955
   1    0.955    0.973
```

#### Exact 1+2+3-WL
```text
            0        1
   0    0.935    0.927
   1    0.927    0.940
```

#### C-3-WL
```text
            0        1
   0    1.000    0.999
   1    0.999    1.000
```

#### C-1+2+3-WL
```text
            0        1
   0    0.954    0.948
   1    0.948    0.956
```

---

## Dataset: PTC_MR

- Total graphs in PyG TUDataset: 344
- Graphs used: 344
- Used label distribution: 0:192, 1:152
- Average selected nodes: 14.3
- Max selected nodes: 64
- Saved kernels: `results\continuous_wl_h3_exact_ptc_mr.npz`
- Covariance plot: `results\continuous_wl_cov_h3_exact_ptc_mr.png`

### Same-vs-Different Label Statistics

| Kernel | Same Mean | Diff Mean | Mean Diff | Ratio | p-value |
|---|---:|---:|---:|---:|---:|
| Exact 1-WL | 0.7890 | 0.7825 | 0.0065 | 1.0083 | 3.30e-11 |
| C-1-WL | 0.7812 | 0.7746 | 0.0066 | 1.0085 | 1.26e-10 |
| Exact 2-WL | 0.8246 | 0.8166 | 0.0080 | 1.0098 | 1.74e-14 |
| C-2-WL | 0.7925 | 0.7868 | 0.0057 | 1.0073 | 1.53e-08 |
| Exact 1+2-WL | 0.8068 | 0.7996 | 0.0072 | 1.0090 | 2.54e-15 |
| C-1+2-WL | 0.7869 | 0.7807 | 0.0062 | 1.0079 | 2.22e-12 |
| Exact 3-WL | 0.7448 | 0.7262 | 0.0185 | 1.0255 | 1.47e-16 |
| Exact 1+2+3-WL | 0.7861 | 0.7751 | 0.0110 | 1.0142 | 4.67e-17 |
| C-3-WL | 0.9944 | 0.9938 | 0.0005 | 1.0005 | 9.87e-10 |
| C-1+2+3-WL | 0.8560 | 0.8518 | 0.0043 | 1.0050 | 1.49e-12 |

### Covariance Matrices

#### Exact 1-WL
```text
            0        1
   0    0.811    0.783
   1    0.783    0.756
```

#### C-1-WL
```text
            0        1
   0    0.804    0.775
   1    0.775    0.748
```

#### Exact 2-WL
```text
            0        1
   0    0.845    0.817
   1    0.817    0.795
```

#### C-2-WL
```text
            0        1
   0    0.806    0.787
   1    0.787    0.774
```

#### Exact 1+2-WL
```text
            0        1
   0    0.828    0.800
   1    0.800    0.776
```

#### C-1+2-WL
```text
            0        1
   0    0.805    0.781
   1    0.781    0.761
```

#### Exact 3-WL
```text
            0        1
   0    0.789    0.726
   1    0.726    0.677
```

#### Exact 1+2+3-WL
```text
            0        1
   0    0.815    0.775
   1    0.775    0.743
```

#### C-3-WL
```text
            0        1
   0    0.995    0.994
   1    0.994    0.993
```

#### C-1+2+3-WL
```text
            0        1
   0    0.868    0.852
   1    0.852    0.838
```

---
