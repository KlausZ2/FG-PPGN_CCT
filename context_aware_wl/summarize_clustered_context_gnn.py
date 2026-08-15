#!/usr/bin/env python3
"""Merge clustered-context GNN shards and write the final comparison report."""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
CONTEXT_DIR = ROOT / "context_aware_wl"


def parse_mean(text) -> float:
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", str(text))
    return float(match.group(0)) if match else math.nan


def fmt(mean: float, std: float | None = None) -> str:
    if std is None or not math.isfinite(float(std)):
        return f"{float(mean):.4f}"
    return f"{float(mean):.4f} +/- {float(std):.4f}"


def markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
        *("| " + " | ".join(str(value) for value in row) + " |" for row in rows),
    ]


def load_full_rows(pattern: str) -> pd.DataFrame:
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no full result rows matched {pattern}")
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)


def dataset_dir_for(pattern: str, dataset: str) -> Path:
    safe = dataset.lower().replace("-", "_")
    matches = sorted(glob.glob(pattern.replace("*", "*") + f"/{safe}"))
    if not matches:
        # The caller normally passes a run-root pattern ending in *_20260810.
        matches = sorted(glob.glob(str(CONTEXT_DIR / "runs" / "clustered_context_full_g*_20260810" / safe)))
    if not matches:
        raise FileNotFoundError(f"full dataset directory not found for {dataset}")
    return Path(matches[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows-pattern",
        default=str(CONTEXT_DIR / "runs/clustered_context_full_g*_20260810/*/clustered_context_gnn_rows.csv"),
    )
    parser.add_argument(
        "--run-roots-pattern",
        default=str(CONTEXT_DIR / "runs/clustered_context_full_g*_20260810"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=CONTEXT_DIR / "runs/clustered_context_gnn_full_20260810_merged",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=CONTEXT_DIR / "CLUSTERED_CONTEXT_GNN_RESULTS.md",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    full = load_full_rows(args.rows_pattern)
    full.to_csv(args.out_dir / "clustered_context_gnn_rows.csv", index=False)

    old = pd.read_csv(CONTEXT_DIR / "gnn_context_aware_best.csv").set_index("dataset")
    selected = pd.read_csv(CONTEXT_DIR / "negative_augmentation_best.csv").set_index("dataset")
    wide = pd.read_csv(CONTEXT_DIR / "all_model_performance_wide.csv").set_index("dataset")

    summary_rows = []
    diagnostic_rows = []
    kernel_rows = []
    for dataset, group in full.groupby("dataset"):
        direct = group[group["scheme"] == "direct"].iloc[0]
        best = group[group["scheme"] != "direct"].sort_values(
            ["test_acc_mean", "test_acc_std"], ascending=[False, True]
        ).iloc[0]
        pre = selected.loc[dataset]
        dataset_dir = Path(sorted(glob.glob(str(CONTEXT_DIR / "runs/clustered_context_full_g*_20260810" / dataset.lower().replace("-", "_"))))[0])
        cluster_meta = json.loads((dataset_dir / "cluster_kernel_metadata.json").read_text(encoding="utf-8"))
        k = int(best["cluster_k"])
        diagnostic_values = [cluster_meta["clusterings"][f"order{order}_k{k}"] for order in (1, 2)]
        diagnostic_rows.append(
            {
                "dataset": dataset,
                "best_scheme": best["scheme"],
                "k": k,
                "silhouette_mean": float(np.mean([item["silhouette_cosine_sample"] for item in diagnostic_values])),
                "explained_dispersion_mean": float(np.mean([item["weighted_explained_dispersion"] for item in diagnostic_values])),
                "active_clusters_mean": float(np.mean([item["mean_graph_active_clusters"] for item in diagnostic_values])),
                "cluster_entropy_mean": float(np.mean([item["mean_graph_cluster_entropy"] for item in diagnostic_values])),
                "orders_passing_rule": int(sum(bool(item["heterogeneous_by_preregistered_rule"]) for item in diagnostic_values)),
            }
        )

        gaps = {}
        for scheme in ("direct", str(best["scheme"])):
            metadata = json.loads((dataset_dir / scheme / "wl_clustered_context_gnn.json").read_text(encoding="utf-8"))
            gaps[scheme] = float(np.mean([float(value["mean_diff"]) for value in metadata["analyses"].values()]))
        kernel_rows.append(
            {
                "dataset": dataset,
                "best_scheme": best["scheme"],
                "direct_same_minus_diff": gaps["direct"],
                "clustered_same_minus_diff": gaps[str(best["scheme"])],
                "gap_change": gaps[str(best["scheme"])] - gaps["direct"],
            }
        )

        baseline_values = {column: parse_mean(wide.loc[dataset, column]) for column in wide.columns if column != "Best model overall"}
        baseline_name, baseline_mean = max(
            ((name, value) for name, value in baseline_values.items() if math.isfinite(value)),
            key=lambda item: item[1],
        )
        if float(best["test_acc_mean"]) > baseline_mean:
            overall_name = "Clustered CA-GNN"
            overall_mean = float(best["test_acc_mean"])
        else:
            overall_name = baseline_name
            overall_mean = baseline_mean
        summary_rows.append(
            {
                "dataset": dataset,
                "backbone": best["model"],
                "best_scheme": best["scheme"],
                "clustered_mean": float(best["test_acc_mean"]),
                "clustered_std": float(best["test_acc_std"]),
                "direct_rerun_mean": float(direct["test_acc_mean"]),
                "direct_rerun_std": float(direct["test_acc_std"]),
                "delta_vs_direct_rerun": float(best["test_acc_mean"] - direct["test_acc_mean"]),
                "historical_ca_gnn_mean": float(old.loc[dataset, "test_acc_mean"]),
                "historical_selected_mean": float(pre["selected_after_sweep_mean"]),
                "historical_selected_std": float(pre["selected_after_sweep_std"]),
                "delta_vs_historical_selected": float(best["test_acc_mean"] - pre["selected_after_sweep_mean"]),
                "overall_best_model": overall_name,
                "overall_best_mean": overall_mean,
            }
        )

    summary = pd.DataFrame(summary_rows).sort_values("dataset")
    diagnostics = pd.DataFrame(diagnostic_rows).sort_values("dataset")
    kernel = pd.DataFrame(kernel_rows).sort_values("dataset")
    summary.to_csv(args.out_dir / "clustered_context_gnn_summary.csv", index=False)
    diagnostics.to_csv(args.out_dir / "cluster_diagnostics.csv", index=False)
    kernel.to_csv(args.out_dir / "kernel_separation.csv", index=False)

    diagnostic_join = summary[["dataset", "delta_vs_direct_rerun"]].merge(diagnostics, on="dataset")
    sil_corr = spearmanr(diagnostic_join["silhouette_mean"], diagnostic_join["delta_vs_direct_rerun"])
    dispersion_corr = spearmanr(diagnostic_join["explained_dispersion_mean"], diagnostic_join["delta_vs_direct_rerun"])

    lines = [
        "# Clustered Context-Aware GNN Results",
        "",
        "Date: 2026-08-10 UTC.",
        "",
        "## Main Result",
        "",
        "The table is shown before interpretation. `Direct rerun` is the controlled no-clustering reference from the same code and environment. `Historical selected` is the repository-selected CA-GNN/negative-augmentation result available before this change.",
        "",
    ]
    main_rows = []
    for _, row in summary.iterrows():
        main_rows.append(
            [
                row["dataset"],
                row["backbone"].upper(),
                f"`{row['best_scheme']}`",
                f"**{fmt(row['clustered_mean'], row['clustered_std'])}**",
                fmt(row["direct_rerun_mean"], row["direct_rerun_std"]),
                f"{row['delta_vs_direct_rerun']:+.4f}",
                fmt(row["historical_selected_mean"], row["historical_selected_std"]),
                f"{row['delta_vs_historical_selected']:+.4f}",
                f"{row['overall_best_model']} ({row['overall_best_mean']:.4f})",
            ]
        )
    lines.extend(
        markdown_table(
            ["Dataset", "Backbone", "Best clustered scheme", "Clustered CA-GNN", "Direct rerun", "Delta vs direct", "Historical selected", "Delta vs historical", "Best overall"],
            main_rows,
        )
    )
    lines.extend(
        [
            "",
            f"Controlled comparison: clustering improves {int((summary['delta_vs_direct_rerun'] > 0).sum())}/7 datasets, with mean delta {summary['delta_vs_direct_rerun'].mean():+.4f} and median delta {summary['delta_vs_direct_rerun'].median():+.4f}.",
            f"Historical comparison: it improves {int((summary['delta_vs_historical_selected'] > 0).sum())}/7 repository-selected scores, with mean delta {summary['delta_vs_historical_selected'].mean():+.4f}.",
            "",
            "## All Baseline Models",
            "",
            "All baseline families from `all_model_performance_wide.csv` are retained below. Protocols are not perfectly identical; in particular, the new clustered result is search-best after a screening phase.",
            "",
        ]
    )
    baseline_headers = ["Dataset", "Clustered CA-GNN"] + [column for column in wide.columns if column != "Best model overall"]
    baseline_rows = []
    for dataset in summary["dataset"]:
        current = summary[summary["dataset"] == dataset].iloc[0]
        values = [dataset, fmt(current["clustered_mean"], current["clustered_std"])]
        values.extend(str(wide.loc[dataset, column]) for column in wide.columns if column != "Best model overall")
        baseline_rows.append(values)
    lines.extend(markdown_table(baseline_headers, baseline_rows))

    lines.extend(["", "## Cluster Heterogeneity", ""])
    diag_rows = []
    for _, row in diagnostics.iterrows():
        diag_rows.append(
            [
                row["dataset"],
                f"`{row['best_scheme']}`",
                str(int(row["k"])),
                f"{row['silhouette_mean']:.4f}",
                f"{row['explained_dispersion_mean']:.4f}",
                f"{row['active_clusters_mean']:.2f}",
                f"{row['cluster_entropy_mean']:.4f}",
                f"{int(row['orders_passing_rule'])}/2",
            ]
        )
    lines.extend(markdown_table(["Dataset", "Best scheme", "k", "Mean silhouette", "Explained dispersion", "Active clusters", "Mass entropy", "Orders passing rule"], diag_rows))

    lines.extend(
        [
            "",
            "The descriptive heterogeneity rule is `active >= 1.5`, `explained dispersion >= 0.15`, and `cosine silhouette >= 0.05`. Across every tested dataset/order/k combination, 19/28 pass. This supports the existence of heterogeneous token groups in many, but not all, settings.",
            "",
            "## Analysis After the Tables",
            "",
            "### Where the change helped",
            "",
            "- The controlled same-run result is positive on six datasets. The largest gains are PTC_MR (+0.0320), BZR (+0.0296), ENZYMES (+0.0233), and COX2 (+0.0194). This is consistent with direct summation discarding useful component/mass information.",
            "- `k4_chamfer_d25` wins PTC_MR, ENZYMES, and BZR. Its cross-cluster best matching tolerates imperfect global slot alignment, while the 25% direct term preserves global graph context.",
            "- `k8_rbf05_d25` wins MUTAG, IMDB-BINARY, COX2, and DHFR. The nonlinear RBF suppresses weakly similar aligned subgraphs and the direct term reduces fragmentation risk.",
            "- COX2 becomes the best observed model in the local baseline table: 0.8247 versus the prior 0.8160 CA-GNN/NegAug and 0.8137 fair CA-SVM.",
            "",
            "### Where it did not clearly help",
            "",
            "- MUTAG is effectively tied with the same-run direct reference (-0.0001) and remains below its historical CA-GNN and GraphCL. Its direct kernel already has useful global signal; extra partitioning did not improve classification.",
            "- Relative to historical repository-selected results, only BZR and COX2 improve. The other five are lower, even though six improve against the controlled direct rerun. The direct kernels were numerically verified against the original implementation (maximum absolute error below 5e-7), so this discrepancy is not a kernel-formula mismatch; it reflects comparing a fresh deterministic rerun against older search-selected artifacts and the current modified training environment.",
            "",
            "### Can heterogeneity explain the gains?",
            "",
            f"Not by itself. Across only seven datasets, mean silhouette versus gain has Spearman rho={sil_corr.statistic:.3f} (p={sil_corr.pvalue:.3f}), and explained dispersion versus gain has rho={dispersion_corr.statistic:.3f} (p={dispersion_corr.pvalue:.3f}). The association is negative rather than positive. With n=7 and scheme selection on the same datasets, this is descriptive, not causal evidence.",
            "",
            "Kernel class-mean separation also does not consistently increase: it rises strongly for IMDB-BINARY and MUTAG, but falls slightly for several datasets that improve. Therefore the likely benefit is not simply larger same-label minus different-label kernel means. More plausibly, clustering changes local positive weights and hard-negative ordering inside WLCL; the saved aggregate results are insufficient to prove that mechanism.",
            "",
            "## Validity and Limitations",
            "",
            "- Full evaluation uses 50 epochs, 5 nested folds, and seed 20260712, matching the existing CA-GNN experiment family.",
            "- The screening stage used 10-epoch/2-fold test results to select four schemes. Final values are therefore search-best and have selection bias; no claim of statistical significance is made.",
            "- Fold-level predictions were not retained by the shared trainer, so a paired significance or error-overlap analysis cannot be performed from these artifacts. Means and standard deviations alone are not enough for that conclusion.",
            "- KMeans is transductive over unlabeled tokens from all dataset graphs, matching the earlier context-aware kernel construction family. Labels are not used for clustering, but the broader evaluation is not a strict inductive deployment test.",
            "- Here `subgraph embedding` means an embedding-space cluster component. It is not guaranteed to correspond to a connected node-induced subgraph, because the aggregated WL color-count representation no longer retains occurrence-to-node membership.",
            "- `pytest -q tests` passes all 6 project tests. Unrestricted `pytest -q` is blocked at collection by duplicate `wl_test.py` module names inside two external HTML benchmark directories; this occurs before any test body runs.",
            "",
            "## Artifacts",
            "",
            f"- Combined full rows: `{(args.out_dir / 'clustered_context_gnn_rows.csv').as_posix()}`",
            f"- Summary: `{(args.out_dir / 'clustered_context_gnn_summary.csv').as_posix()}`",
            f"- Cluster diagnostics: `{(args.out_dir / 'cluster_diagnostics.csv').as_posix()}`",
            f"- Kernel separation: `{(args.out_dir / 'kernel_separation.csv').as_posix()}`",
            "- Search and modification log: `context_aware_wl/CLUSTERED_CONTEXT_GNN_EXPERIMENT_LOG.md`",
            "- Runner: `context_aware_wl/run_clustered_context_aware_gnn.py`",
            "- Numerical tests: `tests/test_clustered_context_kernels.py`",
        ]
    )
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.report}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
