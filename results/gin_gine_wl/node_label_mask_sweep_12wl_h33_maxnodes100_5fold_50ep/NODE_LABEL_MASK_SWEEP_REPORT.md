# Node-label Mask Sweep Report

- Figure: `/data2/zhzklaus/wlcl-gnn/results/gin_gine_wl/node_label_mask_sweep_12wl_h33_maxnodes100_5fold_50ep/node_label_mask_sweep_report.png`
- Summary CSV: `/data2/zhzklaus/wlcl-gnn/results/gin_gine_wl/node_label_mask_sweep_12wl_h33_maxnodes100_5fold_50ep/mask_sweep_summary.csv`

| Dataset | Setting | GIN | WLCL | Delta | Mask |
|---|---|---:|---:|---:|---|
| MUTAG | no mask | 0.7987 | 0.8092 | 0.0105 | [] |
| MUTAG | random median | 0.8060 | 0.8009 | -0.0051 | median over random masks |
| MUTAG | random best WLCL acc | 0.8090 | 0.8405 | 0.0316 | [4, 5] |
| MUTAG | random best delta | 0.8090 | 0.8405 | 0.0316 | [4, 5] |
| PTC_MR | no mask | 0.6393 | 0.6424 | 0.0030 | [] |
| PTC_MR | random median | 0.6192 | 0.6162 | -0.0030 | median over random masks |
| PTC_MR | random best WLCL acc | 0.6600 | 0.6396 | -0.0204 | [0, 5] |
| PTC_MR | random best delta | 0.6136 | 0.6336 | 0.0200 | [2, 12, 14] |