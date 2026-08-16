#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


DATASETS = ["MUTAG", "PTC_MR", "ENZYMES", "IMDB-BINARY", "BZR", "COX2", "DHFR"]


def load(path: Path) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows[row["dataset"]] = {
                "test": float(row.get("best_test_acc_mean") or row.get("test_acc_mean")),
                "test_std": float(row.get("best_test_acc_std") or row.get("test_acc_std") or 0.0),
                "val": float(row.get("best_val_acc_mean") or row.get("val_acc_mean") or 0.0),
            }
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

    control = load(args.control)
    candidates = {run: load(args.runs_dir / run / "context_aware_gnn_summary.csv") for run in args.runs}
    deltas = []
    print("dataset,selected_run,val,test,base_test,delta")
    for dataset in DATASETS:
        selected_run = max(args.runs, key=lambda run: candidates[run][dataset]["val"])
        selected = candidates[selected_run][dataset]
        base_test = control[dataset]["test"]
        delta = selected["test"] - base_test
        deltas.append(delta)
        print(
            f"{dataset},{selected_run},{selected['val']:.6f},{selected['test']:.6f},"
            f"{base_test:.6f},{delta:+.6f}"
        )
    gains = sum(delta for delta in deltas if delta > 0)
    losses = sum(-delta for delta in deltas if delta < 0)
    print(f"positive={sum(delta > 0 for delta in deltas)}")
    print(f"delta_sum={sum(deltas):+.6f}")
    print(f"delta_mean={sum(deltas) / len(deltas):+.6f}")
    print(f"gain_sum={gains:+.6f}")
    print(f"loss_sum={losses:+.6f}")


if __name__ == "__main__":
    main()
