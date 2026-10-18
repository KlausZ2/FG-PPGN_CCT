#!/usr/bin/env python3
"""Run and summarize the current four-stage CA-GNN component ablation.

The expensive current CA-WL and generative-negative arms were completed by the
paired 2-WL experiment.  This driver runs the missing matched backbone and
exact-hard-WL arms, then verifies and combines all four conditions.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["MUTAG", "PTC_MR", "ENZYMES", "IMDB-BINARY", "COX2", "PROTEINS", "NCI1"]
METHODS = ["backbone", "hard_wl", "ca_wl", "ca_wl_genhn"]
METHOD_LABELS = {
    "backbone": "Backbone only",
    "hard_wl": "Backbone + exact hard WL",
    "ca_wl": "Backbone + current CA-WL",
    "ca_wl_genhn": "Backbone + current CA-WL + generative hard negatives",
}
SEMANTIC_SCHEME = "contextual_infonce_lcb_sparse_consistent"
GENERATIVE_SCHEME = "node_addition_hard_negative"


def slug(name: str) -> str:
    return name.lower().replace("-", "_")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_profile(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["dataset"].upper(): row for row in csv.DictReader(handle)}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def derive_hard_profile(source: Path, destination: Path) -> None:
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    if not rows or "fusion" not in fieldnames:
        raise RuntimeError(f"Invalid current profile: {source}")
    for row in rows:
        row["fusion"] = "hard_sep"
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def one_row(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if len(payload) != 1:
        raise RuntimeError(f"Expected one result row in {path}, found {len(payload)}")
    return payload[0]


def selected_reference_row(root: Path, dataset: str, pair_mode: str) -> dict:
    return one_row(root / pair_mode / slug(dataset) / "context_aware_gnn_rows.json")


def prediction_index(record: dict) -> dict[int, tuple[int, int]]:
    with Path(record["oof_predictions"]).open(newline="", encoding="utf-8") as handle:
        return {
            int(row["graph_id"]): (int(row["fold"]), int(row["true_label"]))
            for row in csv.DictReader(handle)
        }


def parse_schemes(record: dict) -> list[str]:
    value = record.get("negative_schemes", "[]")
    return list(json.loads(value)) if isinstance(value, str) else list(value)


def check_model_config(dataset: str, record: dict, profile: dict[str, str]) -> None:
    expected = {
        "model": profile["best_model"],
        "hidden_dim": int(profile["hidden_dim"]),
        "num_layers": int(profile["num_layers"]),
        "dropout": float(profile["dropout"]),
        "sortpool_k": int(profile["sortpool_k"]),
        "wl2_pair_mode": profile["wl2_pair_mode"],
    }
    for key, value in expected.items():
        actual = record.get(key)
        if isinstance(value, float):
            equal = abs(float(actual) - value) < 1.0e-12
        else:
            equal = actual == value
        if not equal:
            raise RuntimeError(f"{dataset}: {key}={actual!r}, expected {value!r}")
    if int(record["epochs"]) != 50 or int(record["splits"]) != 5:
        raise RuntimeError(f"{dataset}: expected 50 epochs and five CV folds")


def summarize(
    out: Path,
    manifest: dict,
    ca_wl_root: Path,
    genaug_root: Path,
) -> list[dict]:
    profile = read_profile(Path(manifest["current_profile"]))
    long_rows: list[dict] = []
    audit: dict[str, dict] = {}

    for label, root in (("CA-WL", ca_wl_root), ("generative", genaug_root)):
        reference_manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if int(reference_manifest["seed"]) != int(manifest["seed"]):
            raise RuntimeError(
                f"{label} reference seed={reference_manifest['seed']}, "
                f"expected {manifest['seed']}"
            )
        missing = sorted(set(manifest["datasets"]) - set(reference_manifest["datasets"]))
        if missing:
            raise RuntimeError(f"{label} reference is missing datasets: {missing}")

    for dataset in manifest["datasets"]:
        profile_row = profile[dataset]
        pair_mode = profile_row["wl2_pair_mode"]
        fresh_path = out / "backbone_hard" / slug(dataset) / "context_aware_gnn_rows.json"
        if not fresh_path.exists():
            continue
        fresh_rows = json.loads(fresh_path.read_text(encoding="utf-8"))
        by_fusion = {row["fusion"]: row for row in fresh_rows}
        if set(by_fusion) != {"baseline", "hard_sep"}:
            raise RuntimeError(f"{dataset}: unexpected fresh fusions {sorted(by_fusion)}")

        records = {
            "backbone": by_fusion["baseline"],
            "hard_wl": by_fusion["hard_sep"],
            "ca_wl": selected_reference_row(ca_wl_root, dataset, pair_mode),
            "ca_wl_genhn": selected_reference_row(genaug_root, dataset, pair_mode),
        }
        for record in records.values():
            check_model_config(dataset, record, profile_row)
        if records["ca_wl"]["fusion"] != profile_row["fusion"]:
            raise RuntimeError(f"{dataset}: CA-WL fusion does not match the current profile")
        if records["ca_wl_genhn"]["fusion"] != profile_row["fusion"]:
            raise RuntimeError(f"{dataset}: generative fusion does not match the current profile")
        expected_schemes = {
            "backbone": [],
            "hard_wl": [],
            "ca_wl": [SEMANTIC_SCHEME],
            "ca_wl_genhn": [SEMANTIC_SCHEME, GENERATIVE_SCHEME],
        }
        for method, record in records.items():
            if parse_schemes(record) != expected_schemes[method]:
                raise RuntimeError(
                    f"{dataset}/{method}: schemes={parse_schemes(record)}, "
                    f"expected={expected_schemes[method]}"
                )

        prediction_sets = {method: prediction_index(record) for method, record in records.items()}
        reference_predictions = prediction_sets["backbone"]
        aligned = all(predictions == reference_predictions for predictions in prediction_sets.values())
        if not aligned:
            raise RuntimeError(f"{dataset}: test fold or true-label assignment differs across conditions")

        diagnostics = json.loads(records["ca_wl_genhn"].get("augmentation_diagnostics", "{}"))
        generated = int(diagnostics.get("node_add_hard_negative_generated_count", 0))
        accepted = int(diagnostics.get("node_add_hard_negative_selected_count", 0))
        audit[dataset] = {
            "graphs": len(reference_predictions),
            "backbone": profile_row["best_model"],
            "pair_mode": pair_mode,
            "folds_and_true_labels_aligned": aligned,
            "generative_candidates": generated,
            "accepted_generative_hard_negatives": accepted,
        }
        for method in METHODS:
            record = records[method]
            long_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "backbone": record["model"],
                    "wl2_pair_mode": pair_mode,
                    "uses_gnn_backbone": True,
                    "uses_exact_hard_wl": method == "hard_wl",
                    "uses_current_ca_wl": method in {"ca_wl", "ca_wl_genhn"},
                    "uses_generative_hard_negative_sampling": method == "ca_wl_genhn",
                    "test_accuracy_mean": float(record["test_acc_mean"]),
                    "test_accuracy_fold_std": float(record["test_acc_std"]),
                    "validation_accuracy_mean": float(record["val_acc_mean"]),
                    "train_seconds": float(record["train_seconds"]),
                    "generative_candidates": generated if method == "ca_wl_genhn" else 0,
                    "accepted_generative_hard_negatives": accepted if method == "ca_wl_genhn" else 0,
                    "result_file": str(Path(record["oof_predictions"]).resolve()),
                }
            )

    write_csv(out / "ablation_results.csv", long_rows)
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if not long_rows:
        return []

    completed = [dataset for dataset in manifest["datasets"] if dataset in audit]
    indexed = {(row["dataset"], row["method"]): row for row in long_rows}
    macro = {
        method: float(np.mean([indexed[(dataset, method)]["test_accuracy_mean"] for dataset in completed]))
        for method in METHODS
    }
    component_flags = {
        "backbone": ("Yes", "No", "No", "No"),
        "hard_wl": ("Yes", "Yes", "No", "No"),
        "ca_wl": ("Yes", "No", "Yes", "No"),
        "ca_wl_genhn": ("Yes", "No", "Yes", "Yes"),
    }
    lines = [
        "# Current CA-GNN Component Ablation",
        "",
        (
            f"Completed {len(completed)}/{len(manifest['datasets'])} datasets with seed "
            f"{manifest['seed']}, 50 epochs, and five-fold nested cross-validation. "
            "Values are mean test accuracy ± standard deviation across folds."
        ),
        "",
        "## Component Table",
        "",
        "| Method | GNN backbone | Exact hard WL | Current CA-WL | Generative hard-negative sampling | Macro accuracy |",
        "|---|:---:|:---:|:---:|:---:|---:|",
    ]
    for method in METHODS:
        flags = component_flags[method]
        lines.append(
            f"| {METHOD_LABELS[method]} | {flags[0]} | {flags[1]} | {flags[2]} | {flags[3]} | "
            f"{100.0 * macro[method]:.2f}% |"
        )
    lines.extend(
        [
            "",
            "## Results by Dataset",
            "",
            "| Dataset | Backbone | 2-WL pairs | Backbone only | + Exact hard WL | + Current CA-WL | + CA-WL + GenHN |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for dataset in completed:
        values = []
        for method in METHODS:
            row = indexed[(dataset, method)]
            values.append(
                f"{100.0 * row['test_accuracy_mean']:.2f} ± "
                f"{100.0 * row['test_accuracy_fold_std']:.2f}%"
            )
        lines.append(
            f"| {dataset} | {audit[dataset]['backbone'].upper()} | {audit[dataset]['pair_mode']} | "
            + " | ".join(values)
            + " |"
        )
    lines.append(
        "| **Macro average** | Dataset-specific | Dataset-specific | "
        + " | ".join(f"**{100.0 * macro[method]:.2f}%**" for method in METHODS)
        + " |"
    )
    lines.extend(
        [
            "",
            "## Protocol and Interpretation",
            "",
            "- Every condition uses the dataset-specific backbone, architecture, node-label mask, WL depths, and 2-WL pair mode from `configs/ca_gnn_current.csv`.",
            "- Exact hard WL uses normalized exact 1-WL and 2-WL color-count kernels as two guidance banks. The CA-WL rows instead use the current selected context/fusion profile; selected CA fusions may internally retain their configured exact-kernel blend.",
            "- The CA-WL condition keeps the current semantic LCB negative weighting. The final condition changes only the addition of node-addition generative hard negatives and its validation-gradient gate.",
            "- Backbone and exact-hard-WL rows were run by this experiment. The two CA-WL rows reuse the completed paired current-profile runs listed in `manifest.json`; their training implementation, seed, folds, epochs, and model hyperparameters were audited here.",
            "- This is a single-seed ablation. Fold standard deviations are descriptive and are not multi-seed uncertainty estimates.",
            "",
            "## Generative-Negative Activity",
            "",
            "| Dataset | Generated candidates | Accepted hard negatives |",
            "|---|---:|---:|",
        ]
    )
    for dataset in completed:
        lines.append(
            f"| {dataset} | {audit[dataset]['generative_candidates']:,} | "
            f"{audit[dataset]['accepted_generative_hard_negatives']:,} |"
        )
    lines.extend(
        [
            "",
            "A zero count means the generative loss was not applied for that dataset under the current informativeness gate.",
            "",
            "Machine-readable metrics are in `ablation_results.csv`; fold/label and component checks are in `audit.json`; commands, source hashes, and reference runs are in `manifest.json`.",
        ]
    )
    (out / "ABLATION_TABLE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return long_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--cuda-devices", nargs="+", default=["4", "5", "6", "7"])
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT / "results/current_ca_gnn_component_ablation_20261001",
    )
    parser.add_argument(
        "--ca-wl-run-dir",
        type=Path,
        default=ROOT / "results/wl2_pair_ablation_20260930",
    )
    parser.add_argument(
        "--genaug-run-dir",
        type=Path,
        default=ROOT / "results/wl2_pair_ablation_genaug_20260930",
    )
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    args.datasets = [item.upper() for item in args.datasets]
    out = args.run_dir.resolve()
    manifest_path = out / "manifest.json"
    ca_wl_root = args.ca_wl_run_dir.resolve()
    genaug_root = args.genaug_run_dir.resolve()

    if args.summarize_only:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = summarize(out, manifest, ca_wl_root, genaug_root)
        print(f"Summarized {len(rows)} rows to {out / 'ABLATION_TABLE.md'}")
        return
    if manifest_path.exists():
        raise RuntimeError("Run directory already initialized; use a new directory or --summarize-only")

    out.mkdir(parents=True, exist_ok=True)
    snapshot = out / "snapshot"
    source_files = [
        "scripts/run_current_ca_gnn_ablation.py",
        "scripts/train_gin_gine_wl_node_labels.py",
        "context_aware_wl/run_context_aware_gnn_search.py",
        "context_aware_wl/run_context_aware_small3.py",
        "configs/ca_gnn_current.csv",
    ]
    checksums = {}
    for name in source_files:
        source = ROOT / name
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        checksums[name] = sha256(target)
    hard_profile = snapshot / "configs/ca_gnn_hard_wl.csv"
    derive_hard_profile(snapshot / "configs/ca_gnn_current.csv", hard_profile)
    checksums["configs/ca_gnn_hard_wl.csv"] = sha256(hard_profile)

    for reference in (ca_wl_root, genaug_root):
        if not (reference / "manifest.json").exists():
            raise FileNotFoundError(f"Missing reference manifest: {reference}")
    manifest = {
        "datasets": args.datasets,
        "seed": args.seed,
        "current_profile": str(snapshot / "configs/ca_gnn_current.csv"),
        "hard_wl_profile": str(hard_profile),
        "ca_wl_reference": str(ca_wl_root),
        "genaug_reference": str(genaug_root),
        "source_sha256": checksums,
        "commands": {},
        "timings": {},
        "failures": [],
    }
    (out / "logs").mkdir()
    (out / "backbone_hard").mkdir()
    tasks = []
    for index, dataset in enumerate(args.datasets):
        command = [
            sys.executable,
            str(ROOT / "context_aware_wl/run_context_aware_gnn_search.py"),
            "--datasets",
            dataset,
            "--models",
            "auto",
            "--use-best-gnn-configs",
            "--best-gnn-config-csv",
            str(hard_profile),
            "--include-baseline",
            "--epochs",
            "50",
            "--cv-folds",
            "5",
            "--cv-protocol",
            "nested",
            "--seed",
            str(args.seed),
            "--wl2-mode",
            "exact",
            "--wl2-pair-mode",
            "auto",
            "--runs-dir",
            str(out / "backbone_hard"),
            "--run-name",
            slug(dataset),
        ]
        gpu = args.cuda_devices[index % len(args.cuda_devices)]
        key = dataset
        manifest["commands"][key] = {
            "argv": command,
            "CUDA_VISIBLE_DEVICES": gpu,
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        tasks.append((key, gpu, command))
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def run(task: tuple[str, str, list[str]]) -> tuple[str, int, float]:
        key, gpu, command = task
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES=gpu,
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            PYTHONUNBUFFERED="1",
        )
        started = time.monotonic()
        print(f"START {key} gpu={gpu}", flush=True)
        with (out / "logs" / f"{slug(key)}.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        return key, process.returncode, time.monotonic() - started

    with ThreadPoolExecutor(max_workers=len(args.cuda_devices)) as pool:
        futures = [pool.submit(run, task) for task in tasks]
        for future in as_completed(futures):
            key, returncode, elapsed = future.result()
            manifest["timings"][key] = elapsed
            if returncode:
                manifest["failures"].append({"task": key, "returncode": returncode})
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(f"DONE {key} rc={returncode} seconds={elapsed:.1f}", flush=True)
            summarize(out, manifest, ca_wl_root, genaug_root)

    rows = summarize(out, manifest, ca_wl_root, genaug_root)
    if manifest["failures"] or len(rows) != 4 * len(args.datasets):
        raise RuntimeError(f"Incomplete experiment: failures={manifest['failures']}, rows={len(rows)}")
    print(f"Complete: {out / 'ABLATION_TABLE.md'}")


if __name__ == "__main__":
    main()
