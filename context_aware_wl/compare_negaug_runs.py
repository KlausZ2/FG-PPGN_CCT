#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


DATASETS = ["MUTAG", "PTC_MR", "ENZYMES", "IMDB-BINARY", "BZR", "COX2", "DHFR"]


def load_summary(path: Path) -> dict[str, tuple[float, float]]:
    rows: dict[str, tuple[float, float]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            dataset = row["dataset"]
            mean = float(row.get("test_acc_mean") or row.get("best_test_acc_mean"))
            std = float(row.get("test_acc_std") or row.get("best_test_acc_std") or 0.0)
            rows[dataset] = (mean, std)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--runs-dir", type=Path, default=Path(__file__).resolve().parent / "runs")
    parser.add_argument(
        "--control",
        type=Path,
        default=Path(__file__).resolve().parent / "runs/negaug_v2_control_none_20260815_222841/context_aware_gnn_summary.csv",
    )
    args = parser.parse_args()

    control = load_summary(args.control)
    for run in args.runs:
        path = args.runs_dir / run / "context_aware_gnn_summary.csv"
        values = load_summary(path)
        positive = 0
        tied = 0
        print(f"\n{run}")
        for dataset in DATASETS:
            mean, std = values[dataset]
            base_mean, _ = control[dataset]
            delta = mean - base_mean
            if delta > 1.0e-9:
                positive += 1
            elif abs(delta) <= 1.0e-9:
                tied += 1
            print(f"{dataset:12s} base={base_mean:.4f} run={mean:.4f} std={std:.4f} delta={delta:+.4f}")
        print(f"positive={positive} tied={tied}")


if __name__ == "__main__":
    main()
