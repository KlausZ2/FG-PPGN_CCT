# Context-Aware GNN Backbone Search

Date: 2026-08-08

Goal: keep the context-aware WL signal, remove the SVM classifier, and use a
trainable GNN backbone. All final candidates below use 5-fold nested CV,
50 training epochs, seed 20260712, and no SVM at training or evaluation time.

## What Was Tried

- Backbones: GIN, GINE, DGCNN, GCN, GraphSAGE, GAT, and PNA.
- Context candidates: top context-aware SVM kernel configs were used only as
  guidance to choose WL/context settings.
- Fusion modes:
  - `ca_sep`: separate context-aware 1-WL and 2-WL kernels as WLCL guidance.
  - `ca_sep_sharp`: context/hard-kernel blend with gamma sharpening.
  - `ca_fused`: one SVM-style fused kernel used as WLCL guidance.
  - `ca_learned`: learned pair-affinity over context-aware pair features.
- Search stages:
  - quick 8-epoch screening over auto backbones and all fusion modes.
  - full 50-epoch all-backbone top1 sweep.
  - targeted top2 context-config sweeps on promising backbones.
  - narrow hyperparameter refinements around the best models
    (`hidden_dim=128`, 3 or 4 layers, dropout 0.3/0.5).
- Hardware usage: parallel runs were scheduled across CUDA devices 4, 5, 6,
  and 7, with additional refinement jobs launched as devices freed up.

## Final Best Context-Aware GNNs

| Dataset | Best backbone | Fusion | Accuracy |
| --- | --- | --- | --- |
| MUTAG | DGCNN | `ca_sep` | 0.8718 +/- 0.0673 |
| PTC_MR | DGCNN | `ca_sep` | 0.6394 +/- 0.0758 |
| ENZYMES | DGCNN | `ca_learned` | 0.4250 +/- 0.0450 |
| IMDB-BINARY | GCN | `ca_learned` | 0.7530 +/- 0.0424 |
| BZR | GINE | `ca_sep` | 0.8642 +/- 0.0351 |
| COX2 | GCN | `ca_learned` | 0.8160 +/- 0.0352 |
| DHFR | GIN | `ca_sep` | 0.7963 +/- 0.0285 |

## Recommended Configs

| Dataset | Config |
| --- | --- |
| MUTAG | DGCNN, hidden 64, 3 layers, dropout 0.5, `ca_random_graph`, h=(3,1), mask=[0,2,3], `ca_sep` |
| PTC_MR | DGCNN, hidden 128, 3 layers, dropout 0.3, `ca_random_graph`, h=(6,3), mask=[1,2,6,16], `ca_sep` |
| ENZYMES | DGCNN, hidden 128, 4 layers, dropout 0.3, `ca_cooccur_graph`, h=(3,1), no mask, `ca_learned` |
| IMDB-BINARY | GCN, hidden 128, 4 layers, dropout 0.3, `ca_cooccur_graph`, h=(2,1), no mask, `ca_learned` |
| BZR | GINE, hidden 128, 4 layers, dropout 0.3, `ca_random_graph`, h=(4,3), mask=[23], `ca_sep` |
| COX2 | GCN, hidden 128, 4 layers, dropout 0.3, `ca_cooccur_graph`, h=(3,1), no mask, `ca_learned` |
| DHFR | GIN, hidden 128, 4 layers, dropout 0.3, `ca_cooccur_graph`, h=(7,1), mask=[12,13,16,28,41,47,52], `ca_sep` |

## Notes

- The strongest pattern was not one universal backbone. DGCNN won MUTAG,
  PTC_MR, and ENZYMES; GCN won IMDB-BINARY and COX2; GINE won BZR; GIN won
  DHFR.
- `ca_learned` helped most on ENZYMES, IMDB-BINARY, and COX2. `ca_sep`
  was better on MUTAG, PTC_MR, BZR, and DHFR.
- The 128-dim refinement was important: it materially improved PTC_MR,
  ENZYMES, IMDB-BINARY, BZR, COX2, and DHFR. MUTAG stayed best with the
  original 64-dim DGCNN setting.
- Dropout 0.5 did not improve ENZYMES over dropout 0.3 in the focused
  DGCNN refinement.
- The aggregate machine-readable final table is in
  `context_aware_wl/gnn_context_aware_best.csv`.

## Main Run Artifacts

- Full all-backbone top1 run:
  `context_aware_wl/runs/context_gnn_full_top1_allmodels_20260808/`
- Targeted top2 runs:
  `context_aware_wl/runs/context_gnn_target_top2_mbe_20260808/`
  `context_aware_wl/runs/context_gnn_target_top2_ptc_20260808/`
  `context_aware_wl/runs/context_gnn_target_top2_imdb_cox2_20260808/`
  `context_aware_wl/runs/context_gnn_target_top2_dhfr_20260808/`
- Refinement runs:
  `context_aware_wl/runs/context_gnn_refine_dhfr_gin128_l4_drop03_20260808/`
  `context_aware_wl/runs/context_gnn_refine_ptc_dgcnn_pna_128_l4_drop03_20260808/`
  `context_aware_wl/runs/context_gnn_refine_imdb_cox2_gcn128_l4_drop03_20260808/`
  `context_aware_wl/runs/context_gnn_refine_mbe_dgcnn128_l4_drop03_20260808/`
  `context_aware_wl/runs/context_gnn_refine_bzr_gine128_l4_drop03_20260808/`
  `context_aware_wl/runs/context_gnn_refine_enzymes_dgcnn128_l4_drop05_20260808/`
  `context_aware_wl/runs/context_gnn_refine_mutag_ptc_dgcnn128_l3_drop03_20260808/`

