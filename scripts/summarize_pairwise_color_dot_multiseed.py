#!/usr/bin/env python3
"""Aggregate completed pairwise color-dot ablations across random seeds."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = (
    ROOT / "results/pairwise_color_dot_ablation_20261001",
    ROOT / "results/pairwise_color_dot_ablation_seed20260713",
    ROOT / "results/pairwise_color_dot_ablation_seed20260714",
)
MODE_LABELS = {
    "graph_sum": "Current graph sum",
    "pair_shifted_linear": "Shifted linear",
    "pair_shifted_quadratic": "Shifted quadratic",
    "pair_squared": "Squared dot",
}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_rows(run_dir: Path) -> tuple[int, list[dict], dict]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("failures"):
        raise RuntimeError(f"source run has failures: {run_dir}: {manifest['failures']}")
    seed = int(manifest["seed"])
    rows = []
    with (run_dir / "ablation_results.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            item = dict(row)
            item["seed"] = seed
            for key in (
                "test_accuracy_mean",
                "test_accuracy_fold_std",
                "validation_accuracy_mean",
                "validation_accuracy_fold_std",
                "train_seconds",
            ):
                item[key] = float(item[key])
            rows.append(item)
    return seed, rows, manifest


def oof_signature(result_json: Path) -> list[tuple[int, int, int]]:
    record = json.loads(result_json.read_text(encoding="utf-8"))[0]
    predictions = Path(record["oof_predictions"])
    rows = []
    with predictions.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append((int(row["graph_id"]), int(row["fold"]), int(row["true_label"])))
    return sorted(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="*", type=Path, default=list(DEFAULT_RUNS))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results/pairwise_color_dot_ablation_3seed_20261001",
    )
    args = parser.parse_args()
    run_dirs = [path.resolve() for path in args.run_dirs]
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    manifests = {}
    for run_dir in run_dirs:
        seed, rows, manifest = load_rows(run_dir)
        if seed in manifests:
            raise ValueError(f"duplicate seed {seed}")
        manifests[seed] = {"run_dir": str(run_dir), "manifest": manifest}
        all_rows.extend(rows)
    seeds = sorted(manifests)
    datasets = list(manifests[seeds[0]]["manifest"]["datasets"])
    modes = list(manifests[seeds[0]]["manifest"]["modes"])
    expected = {(seed, dataset, mode) for seed in seeds for dataset in datasets for mode in modes}
    indexed = {(int(row["seed"]), row["dataset"], row["color_pair_kernel"]): row for row in all_rows}
    if set(indexed) != expected:
        missing = sorted(expected - set(indexed))
        extra = sorted(set(indexed) - expected)
        raise RuntimeError(f"incomplete/mismatched rows; missing={missing}; extra={extra}")

    audit = {"seeds": seeds, "datasets": datasets, "modes": modes, "sources": manifests, "oof_checks": {}}
    for seed in seeds:
        for dataset in datasets:
            key = f"{seed}/{dataset}"
            signatures = {
                mode: oof_signature(Path(indexed[(seed, dataset, mode)]["result_file"]))
                for mode in modes
            }
            reference = signatures["graph_sum"]
            audit["oof_checks"][key] = {
                "graphs": len(reference),
                "same_graph_fold_and_true_label": all(signature == reference for signature in signatures.values()),
            }
            if not audit["oof_checks"][key]["same_graph_fold_and_true_label"]:
                raise RuntimeError(f"OOF membership mismatch for {key}")

    combined_rows = []
    for row in all_rows:
        combined_rows.append(
            {
                "seed": row["seed"],
                "dataset": row["dataset"],
                "color_pair_kernel": row["color_pair_kernel"],
                "test_accuracy_mean": row["test_accuracy_mean"],
                "test_accuracy_fold_std": row["test_accuracy_fold_std"],
                "validation_accuracy_mean": row["validation_accuracy_mean"],
                "validation_accuracy_fold_std": row["validation_accuracy_fold_std"],
                "result_file": row["result_file"],
            }
        )
    write_csv(out / "all_seed_results.csv", combined_rows)

    per_dataset_rows = []
    values = defaultdict(dict)
    for dataset in datasets:
        baseline_test = np.asarray(
            [indexed[(seed, dataset, "graph_sum")]["test_accuracy_mean"] for seed in seeds], dtype=float
        )
        for mode in modes:
            test = np.asarray([indexed[(seed, dataset, mode)]["test_accuracy_mean"] for seed in seeds], dtype=float)
            val = np.asarray(
                [indexed[(seed, dataset, mode)]["validation_accuracy_mean"] for seed in seeds], dtype=float
            )
            delta = test - baseline_test
            row = {
                "dataset": dataset,
                "color_pair_kernel": mode,
                "test_accuracy_seed_mean": float(test.mean()),
                "test_accuracy_seed_std": float(test.std(ddof=1)),
                "validation_accuracy_seed_mean": float(val.mean()),
                "validation_accuracy_seed_std": float(val.std(ddof=1)),
                "paired_test_delta_mean": float(delta.mean()),
                "paired_test_delta_std": float(delta.std(ddof=1)),
                "test_wins_vs_graph_sum": int(np.sum(delta > 1.0e-12)),
                "test_ties_vs_graph_sum": int(np.sum(np.abs(delta) <= 1.0e-12)),
                "seeds": len(seeds),
            }
            per_dataset_rows.append(row)
            values[dataset][mode] = row
    write_csv(out / "per_dataset_summary.csv", per_dataset_rows)

    macro_rows = []
    macro_by_mode = {}
    baseline_by_seed = np.asarray(
        [
            np.mean([indexed[(seed, dataset, "graph_sum")]["test_accuracy_mean"] for dataset in datasets])
            for seed in seeds
        ],
        dtype=float,
    )
    for mode in modes:
        test_by_seed = np.asarray(
            [
                np.mean([indexed[(seed, dataset, mode)]["test_accuracy_mean"] for dataset in datasets])
                for seed in seeds
            ],
            dtype=float,
        )
        val_by_seed = np.asarray(
            [
                np.mean([indexed[(seed, dataset, mode)]["validation_accuracy_mean"] for dataset in datasets])
                for seed in seeds
            ],
            dtype=float,
        )
        delta = test_by_seed - baseline_by_seed
        row = {
            "color_pair_kernel": mode,
            "macro_test_seed_mean": float(test_by_seed.mean()),
            "macro_test_seed_std": float(test_by_seed.std(ddof=1)),
            "macro_validation_seed_mean": float(val_by_seed.mean()),
            "macro_validation_seed_std": float(val_by_seed.std(ddof=1)),
            "paired_macro_test_delta_mean": float(delta.mean()),
            "paired_macro_test_delta_std": float(delta.std(ddof=1)),
            "macro_test_wins_vs_graph_sum": int(np.sum(delta > 1.0e-12)),
            "seeds": len(seeds),
        }
        macro_rows.append(row)
        macro_by_mode[mode] = row
    write_csv(out / "macro_summary.csv", macro_rows)
    selected_mode = max(modes, key=lambda mode: macro_by_mode[mode]["macro_validation_seed_mean"])

    lines = [
        "# Pairwise Color-Dot WL Similarity: Three-Seed Result",
        "",
        f"Seeds: {', '.join(str(seed) for seed in seeds)}. Each seed uses 50 epochs and five-fold nested CV.",
        "Every condition keeps the current dataset-specific CA-GNN profile and changes only the graph-level color-dot aggregation.",
        "",
        "## Test accuracy by dataset",
        "",
        "Values are the mean ± standard deviation of the three per-seed test accuracies.",
        "",
        "| Dataset | Current graph sum | Shifted linear | Shifted quadratic | Squared dot |",
        "|---|---:|---:|---:|---:|",
    ]
    for dataset in datasets:
        cells = []
        for mode in modes:
            row = values[dataset][mode]
            cells.append(
                f"{100.0 * row['test_accuracy_seed_mean']:.2f} ± "
                f"{100.0 * row['test_accuracy_seed_std']:.2f}%"
            )
        lines.append(f"| {dataset} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## Macro comparison",
            "",
            "| Kernel | Macro validation | Macro test | Paired test delta | Seed wins |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for mode in modes:
        row = macro_by_mode[mode]
        lines.append(
            f"| {MODE_LABELS[mode]} | "
            f"{100.0 * row['macro_validation_seed_mean']:.2f} ± {100.0 * row['macro_validation_seed_std']:.2f}% | "
            f"{100.0 * row['macro_test_seed_mean']:.2f} ± {100.0 * row['macro_test_seed_std']:.2f}% | "
            f"{100.0 * row['paired_macro_test_delta_mean']:+.2f} ± "
            f"{100.0 * row['paired_macro_test_delta_std']:.2f} pp | "
            f"{row['macro_test_wins_vs_graph_sum']}/{len(seeds)} |"
        )
    selected = macro_by_mode[selected_mode]
    squared = macro_by_mode["pair_squared"]
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"Macro validation selects `{selected_mode}`. It changes macro test accuracy by "
            f"{100.0 * selected['paired_macro_test_delta_mean']:+.2f} pp on average and beats the current "
            f"kernel in {selected['macro_test_wins_vs_graph_sum']}/{len(seeds)} seeds.",
            "",
            f"`pair_squared` has the largest observed macro test gain "
            f"({100.0 * squared['paired_macro_test_delta_mean']:+.2f} pp; "
            f"{squared['macro_test_wins_vs_graph_sum']}/{len(seeds)} seeds), but its macro validation "
            "accuracy is below the current kernel. It is therefore an interesting PTC_MR-driven signal, "
            "not a validation-supported replacement.",
            "",
            "The linear all-pairs calculation itself is not new: weighted summation before a dot product is "
            "algebraically identical to summing every weighted color-pair dot product. The tested change is "
            "the nonlinear transform before aggregation and self-kernel normalization.",
            "",
            "All graph IDs, test-fold assignments, and true labels match across methods for every seed/dataset. "
            "With only three small datasets and three seeds, the validation advantage remains modest and this "
            "should be treated as an exploratory result.",
            "",
            "Artifacts: `all_seed_results.csv`, `per_dataset_summary.csv`, `macro_summary.csv`, and `audit.json`.",
        ]
    )
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Wrote three-seed report to {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
