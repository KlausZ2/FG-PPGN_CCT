#!/usr/bin/env python3
"""Sweep positive color-pair samples used by soft-WL embedding pretraining."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("MUTAG", "PTC_MR", "COX2")
SAMPLE_COUNTS = (64, 128, 256, 512)
SEEDS = (20260712, 20260713, 20260714)
PAIR_KERNEL = "pair_shifted_quadratic"
CURRENT_REFERENCE = ROOT / "results/pairwise_color_dot_ablation_3seed_20261001/all_seed_results.csv"


def slug(value: str) -> str:
    return value.lower().replace("-", "_")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_current_reference(path: Path) -> dict[tuple[int, str], dict]:
    rows = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["color_pair_kernel"] != PAIR_KERNEL:
                continue
            rows[(int(row["seed"]), row["dataset"])] = {
                "test": float(row["test_accuracy_mean"]),
                "validation": float(row["validation_accuracy_mean"]),
            }
    return rows


def oof_signature(result: dict) -> list[tuple[int, int, int]]:
    rows = []
    with Path(result["oof_predictions"]).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append((int(row["graph_id"]), int(row["fold"]), int(row["true_label"])))
    return sorted(rows)


def result_dir(out: Path, samples: int, seed: int, dataset: str) -> Path:
    name = slug(dataset)
    return out / "runs" / f"samples_{samples}" / f"seed_{seed}" / name / name


def collect(out: Path, manifest: dict) -> list[dict]:
    rows = []
    for samples in manifest["sample_counts"]:
        for seed in manifest["seeds"]:
            for dataset in manifest["datasets"]:
                directory = result_dir(out, samples, seed, dataset)
                result_path = directory / "context_aware_gnn_rows.json"
                if not result_path.exists():
                    continue
                result_rows = json.loads(result_path.read_text(encoding="utf-8"))
                if len(result_rows) != 1:
                    raise RuntimeError(f"expected one row in {result_path}, found {len(result_rows)}")
                result = result_rows[0]
                info_paths = list(directory.glob("*_context_info.json"))
                if len(info_paths) != 1:
                    raise RuntimeError(f"expected one context-info file in {directory}, found {info_paths}")
                info = json.loads(info_paths[0].read_text(encoding="utf-8"))
                base1 = info["1"]["base_metadata"]
                base2 = info["2"]["base_metadata"]
                rows.append(
                    {
                        "seed": seed,
                        "dataset": dataset,
                        "samples_per_graph_per_epoch": samples,
                        "base_mode_1wl": base1["base_mode"],
                        "base_mode_2wl": base2["base_mode"],
                        "positive_pairs_sampled_1wl": int(base1["positive_pairs_sampled"]),
                        "positive_pairs_sampled_2wl": int(base2["positive_pairs_sampled"]),
                        "test_accuracy_mean": float(result["test_acc_mean"]),
                        "test_accuracy_fold_std": float(result["test_acc_std"]),
                        "validation_accuracy_mean": float(result["val_acc_mean"]),
                        "validation_accuracy_fold_std": float(result["val_acc_std"]),
                        "train_seconds": float(result["train_seconds"]),
                        "result_file": str(result_path.resolve()),
                        "oof_predictions": str(Path(result["oof_predictions"]).resolve()),
                    }
                )
    return rows


def summarize(out: Path, manifest: dict) -> list[dict]:
    rows = collect(out, manifest)
    write_csv(out / "all_results.csv", rows)
    if not rows:
        return rows
    indexed = {
        (int(row["seed"]), row["dataset"], int(row["samples_per_graph_per_epoch"])): row
        for row in rows
    }
    expected = {
        (seed, dataset, samples)
        for seed in manifest["seeds"]
        for dataset in manifest["datasets"]
        for samples in manifest["sample_counts"]
    }
    if set(indexed) != expected:
        raise RuntimeError(f"incomplete results: missing={sorted(expected - set(indexed))}")

    audit = {
        "datasets": manifest["datasets"],
        "seeds": manifest["seeds"],
        "sample_counts": manifest["sample_counts"],
        "pair_kernel": PAIR_KERNEL,
        "all_base_modes_cooccur": all(
            row["base_mode_1wl"] == "cooccur" and row["base_mode_2wl"] == "cooccur" for row in rows
        ),
        "oof_checks": {},
    }
    for seed in manifest["seeds"]:
        for dataset in manifest["datasets"]:
            signatures = []
            for samples in manifest["sample_counts"]:
                record = json.loads(
                    Path(indexed[(seed, dataset, samples)]["result_file"]).read_text(encoding="utf-8")
                )[0]
                signatures.append(oof_signature(record))
            same = all(signature == signatures[0] for signature in signatures[1:])
            audit["oof_checks"][f"{seed}/{dataset}"] = {
                "graphs": len(signatures[0]),
                "same_graph_fold_and_true_label": same,
            }
            if not same:
                raise RuntimeError(f"OOF mismatch for {seed}/{dataset}")
    if not audit["all_base_modes_cooccur"]:
        raise RuntimeError("one or more sample-sweep kernels did not activate co-occurrence pretraining")

    current = load_current_reference(Path(manifest["current_profile_reference"]))
    expected_current = {(seed, dataset) for seed in manifest["seeds"] for dataset in manifest["datasets"]}
    if set(current) != expected_current:
        raise RuntimeError(f"current-profile reference mismatch: missing={sorted(expected_current - set(current))}")

    per_dataset_rows = []
    summary = {}
    for dataset in manifest["datasets"]:
        current_test = np.asarray([current[(seed, dataset)]["test"] for seed in manifest["seeds"]])
        current_val = np.asarray([current[(seed, dataset)]["validation"] for seed in manifest["seeds"]])
        summary[dataset] = {
            "current": {
                "test_mean": float(current_test.mean()),
                "test_std": float(current_test.std(ddof=1)),
                "val_mean": float(current_val.mean()),
            }
        }
        sample64 = np.asarray(
            [indexed[(seed, dataset, 64)]["test_accuracy_mean"] for seed in manifest["seeds"]]
        )
        for samples in manifest["sample_counts"]:
            test = np.asarray(
                [indexed[(seed, dataset, samples)]["test_accuracy_mean"] for seed in manifest["seeds"]]
            )
            val = np.asarray(
                [indexed[(seed, dataset, samples)]["validation_accuracy_mean"] for seed in manifest["seeds"]]
            )
            pair_counts_1 = np.asarray(
                [indexed[(seed, dataset, samples)]["positive_pairs_sampled_1wl"] for seed in manifest["seeds"]]
            )
            pair_counts_2 = np.asarray(
                [indexed[(seed, dataset, samples)]["positive_pairs_sampled_2wl"] for seed in manifest["seeds"]]
            )
            item = {
                "dataset": dataset,
                "samples_per_graph_per_epoch": samples,
                "positive_pairs_sampled_1wl_mean": float(pair_counts_1.mean()),
                "positive_pairs_sampled_2wl_mean": float(pair_counts_2.mean()),
                "validation_accuracy_seed_mean": float(val.mean()),
                "validation_accuracy_seed_std": float(val.std(ddof=1)),
                "test_accuracy_seed_mean": float(test.mean()),
                "test_accuracy_seed_std": float(test.std(ddof=1)),
                "paired_test_delta_vs_trained_64_mean": float((test - sample64).mean()),
                "paired_test_delta_vs_current_profile_mean": float((test - current_test).mean()),
                "test_wins_vs_trained_64": int(np.sum(test > sample64 + 1.0e-12)),
                "seeds": len(manifest["seeds"]),
            }
            per_dataset_rows.append(item)
            summary[dataset][samples] = item
    write_csv(out / "per_dataset_summary.csv", per_dataset_rows)

    current_macro_test = np.asarray(
        [
            np.mean([current[(seed, dataset)]["test"] for dataset in manifest["datasets"]])
            for seed in manifest["seeds"]
        ]
    )
    current_macro_val = np.asarray(
        [
            np.mean([current[(seed, dataset)]["validation"] for dataset in manifest["datasets"]])
            for seed in manifest["seeds"]
        ]
    )
    sample64_macro_test = np.asarray(
        [
            np.mean(
                [indexed[(seed, dataset, 64)]["test_accuracy_mean"] for dataset in manifest["datasets"]]
            )
            for seed in manifest["seeds"]
        ]
    )
    macro_rows = []
    macro = {}
    for samples in manifest["sample_counts"]:
        test = np.asarray(
            [
                np.mean(
                    [
                        indexed[(seed, dataset, samples)]["test_accuracy_mean"]
                        for dataset in manifest["datasets"]
                    ]
                )
                for seed in manifest["seeds"]
            ]
        )
        val = np.asarray(
            [
                np.mean(
                    [
                        indexed[(seed, dataset, samples)]["validation_accuracy_mean"]
                        for dataset in manifest["datasets"]
                    ]
                )
                for seed in manifest["seeds"]
            ]
        )
        item = {
            "samples_per_graph_per_epoch": samples,
            "macro_validation_seed_mean": float(val.mean()),
            "macro_validation_seed_std": float(val.std(ddof=1)),
            "macro_test_seed_mean": float(test.mean()),
            "macro_test_seed_std": float(test.std(ddof=1)),
            "paired_macro_test_delta_vs_trained_64_mean": float((test - sample64_macro_test).mean()),
            "paired_macro_test_delta_vs_current_profile_mean": float((test - current_macro_test).mean()),
            "macro_test_wins_vs_trained_64": int(np.sum(test > sample64_macro_test + 1.0e-12)),
            "seeds": len(manifest["seeds"]),
        }
        macro_rows.append(item)
        macro[samples] = item
    write_csv(out / "macro_summary.csv", macro_rows)
    selected_samples = max(
        manifest["sample_counts"], key=lambda samples: macro[samples]["macro_validation_seed_mean"]
    )

    lines = [
        "# Color-Embedding Positive-Pair Sample Sweep",
        "",
        (
            f"Three seeds ({', '.join(str(value) for value in manifest['seeds'])}), 50 epochs, "
            "and five-fold nested CV. The graph kernel is `pair_shifted_quadratic`."
        ),
        "",
        "MUTAG and PTC_MR use random base colors in the current profile, so formula-(6) pretraining is "
        "inactive there. This sweep explicitly switches only their base construction to `cooccur`; COX2 "
        "already uses `cooccur`. All other dataset profiles remain fixed.",
        "",
        "## Test accuracy",
        "",
        "Values are mean ± standard deviation across the three per-seed accuracies.",
        "",
        "| Dataset | Current profile | Trained 64 | Trained 128 | Trained 256 | Trained 512 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for dataset in manifest["datasets"]:
        current_item = summary[dataset]["current"]
        cells = [f"{100.0 * current_item['test_mean']:.2f} ± {100.0 * current_item['test_std']:.2f}%"]
        for samples in manifest["sample_counts"]:
            item = summary[dataset][samples]
            cells.append(
                f"{100.0 * item['test_accuracy_seed_mean']:.2f} ± "
                f"{100.0 * item['test_accuracy_seed_std']:.2f}%"
            )
        lines.append(f"| {dataset} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## Macro selection",
            "",
            "| Samples/graph/epoch | Macro validation | Macro test | Test Δ vs trained 64 | Test Δ vs current profile |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for samples in manifest["sample_counts"]:
        item = macro[samples]
        lines.append(
            f"| {samples} | {100.0 * item['macro_validation_seed_mean']:.2f} ± "
            f"{100.0 * item['macro_validation_seed_std']:.2f}% | "
            f"{100.0 * item['macro_test_seed_mean']:.2f} ± {100.0 * item['macro_test_seed_std']:.2f}% | "
            f"{100.0 * item['paired_macro_test_delta_vs_trained_64_mean']:+.2f} pp | "
            f"{100.0 * item['paired_macro_test_delta_vs_current_profile_mean']:+.2f} pp |"
        )
    selected = macro[selected_samples]
    mutag_64 = summary["MUTAG"][64]
    mutag_256 = summary["MUTAG"][256]
    ptc_64 = summary["PTC_MR"][64]
    ptc_512 = summary["PTC_MR"][512]
    cox2_64 = summary["COX2"][64]
    cox2_512 = summary["COX2"][512]
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"Validation selects {selected_samples} sampled positive pairs per graph per pretraining epoch. "
            f"Its macro test delta is {100.0 * selected['paired_macro_test_delta_vs_trained_64_mean']:+.2f} pp "
            f"versus trained-base 64 and {100.0 * selected['paired_macro_test_delta_vs_current_profile_mean']:+.2f} pp "
            "versus the previous current-profile pairwise kernel.",
            "",
            f"Increasing the sample count is therefore not a useful global change: 256 is effectively tied "
            f"with trained-64 on macro test ({100.0 * macro[256]['paired_macro_test_delta_vs_trained_64_mean']:+.2f} pp), "
            f"while 512 loses {100.0 * abs(macro[512]['paired_macro_test_delta_vs_trained_64_mean']):.2f} pp and wins in "
            f"{macro[512]['macro_test_wins_vs_trained_64']}/{len(manifest['seeds'])} seeds.",
            "",
            f"The one consistent local signal is MUTAG at 256: validation changes by "
            f"{100.0 * (mutag_256['validation_accuracy_seed_mean'] - mutag_64['validation_accuracy_seed_mean']):+.2f} pp "
            f"and test by {100.0 * mutag_256['paired_test_delta_vs_trained_64_mean']:+.2f} pp, with "
            f"{mutag_256['test_wins_vs_trained_64']}/{len(manifest['seeds'])} seed wins. In contrast, moving from "
            f"64 to 512 changes PTC_MR by {100.0 * (ptc_512['test_accuracy_seed_mean'] - ptc_64['test_accuracy_seed_mean']):+.2f} pp "
            f"and COX2 by {100.0 * (cox2_512['test_accuracy_seed_mean'] - cox2_64['test_accuracy_seed_mean']):+.2f} pp.",
            "",
            "The global default should remain 64. A dataset-specific MUTAG `cooccur + 256` setting is worth "
            "confirming independently, but it should not be generalized to PTC_MR or COX2.",
            "",
            "`samples_per_graph` counts sampled distinct-color pairs, not individual colors. Sampling uses "
            "replacement and is repeated independently for five pretraining epochs. The result tables record "
            "the actual accepted pair counts for both 1-WL and 2-WL.",
            "",
            "All compared sample counts have identical graph IDs, fold assignments, and true labels within "
            "each seed/dataset. This remains a three-dataset exploratory sweep.",
            "",
            "Artifacts: `all_results.csv`, `per_dataset_summary.csv`, `macro_summary.csv`, `audit.json`, and `manifest.json`.",
        ]
    )
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--sample-counts", nargs="+", type=int, default=list(SAMPLE_COUNTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--cuda-devices", nargs="+", default=["4", "5", "6", "7"])
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT / "results/color_pretraining_sample_sweep_20261001",
    )
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    args.datasets = [value.upper() for value in args.datasets]
    out = args.run_dir.resolve()
    manifest_path = out / "manifest.json"
    if args.summarize_only:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary_source = out / "summary_snapshot" / "scripts" / Path(__file__).name
        summary_source.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(__file__).resolve(), summary_source)
        manifest["summary_source"] = str(summary_source.resolve())
        manifest["summary_source_sha256"] = sha256(summary_source)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        rows = summarize(out, manifest)
        print(f"Summarized {len(rows)} rows to {out / 'REPORT.md'}", flush=True)
        return
    if manifest_path.exists():
        raise RuntimeError("run directory already initialized; use a new directory or --summarize-only")

    source_names = [
        "scripts/run_color_pretraining_sample_sweep.py",
        "context_aware_wl/run_context_aware_gnn_search.py",
        "context_aware_wl/run_context_aware_small3.py",
        "scripts/train_gin_gine_wl_node_labels.py",
        "configs/ca_gnn_current.csv",
        "context_aware_wl/semantic_lcb_sparse_consistent_per_dataset_v1.json",
    ]
    snapshot = out / "snapshot"
    hashes = {}
    for name in source_names:
        source = ROOT / name
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[name] = sha256(target)
    config = snapshot / "configs/ca_gnn_current.csv"
    negative_config = snapshot / "context_aware_wl/semantic_lcb_sparse_consistent_per_dataset_v1.json"
    manifest = {
        "datasets": args.datasets,
        "sample_counts": args.sample_counts,
        "seeds": args.seeds,
        "pair_kernel": PAIR_KERNEL,
        "context_base_mode": "cooccur",
        "soft_wl_epochs": 5,
        "current_profile_reference": str(CURRENT_REFERENCE.resolve()),
        "source_sha256": hashes,
        "commands": {},
        "timings": {},
        "failures": [],
    }
    (out / "logs").mkdir(parents=True)
    tasks = []
    task_index = 0
    for samples in args.sample_counts:
        for seed in args.seeds:
            for dataset in args.datasets:
                runs_dir = out / "runs" / f"samples_{samples}" / f"seed_{seed}"
                command = [
                    sys.executable,
                    str(ROOT / "context_aware_wl/run_context_aware_gnn_search.py"),
                    "--datasets",
                    dataset,
                    "--models",
                    "auto",
                    "--use-best-gnn-configs",
                    "--best-gnn-config-csv",
                    str(config),
                    "--negative-schemes",
                    "contextual_infonce_lcb_sparse_consistent",
                    "--per-dataset-negative-config",
                    str(negative_config),
                    "--epochs",
                    "50",
                    "--cv-folds",
                    "5",
                    "--cv-protocol",
                    "nested",
                    "--seed",
                    str(seed),
                    "--wl2-mode",
                    "exact",
                    "--wl2-pair-mode",
                    "auto",
                    "--color-pair-kernel",
                    PAIR_KERNEL,
                    "--context-base-mode",
                    "cooccur",
                    "--soft-wl-samples-per-graph",
                    str(samples),
                    "--runs-dir",
                    str(runs_dir),
                    "--run-name",
                    slug(dataset),
                ]
                gpu = args.cuda_devices[task_index % len(args.cuda_devices)]
                task_index += 1
                key = f"samples={samples}/seed={seed}/{dataset}"
                environment = {
                    "CUDA_VISIBLE_DEVICES": gpu,
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "PYTHONUNBUFFERED": "1",
                }
                manifest["commands"][key] = {"argv": command, **environment}
                tasks.append((key, gpu, command, environment))
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    gpu_locks = {gpu: threading.Lock() for gpu in args.cuda_devices}

    def run(task) -> tuple[str, int, float]:
        key, gpu, command, environment = task
        with gpu_locks[gpu]:
            env = os.environ.copy()
            env.update(environment)
            started = time.monotonic()
            print(f"START {key} gpu={gpu}", flush=True)
            log_path = out / "logs" / f"{slug(key.replace('/', '__').replace('=', '_'))}.log"
            with log_path.open("w", encoding="utf-8") as log:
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

    rows = summarize(out, manifest)
    if manifest["failures"]:
        raise RuntimeError(f"{len(manifest['failures'])} workers failed; see {out / 'logs'}")
    print(f"Saved {len(rows)} rows and report to {out}", flush=True)


if __name__ == "__main__":
    main()
