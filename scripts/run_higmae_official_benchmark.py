#!/usr/bin/env python3
"""Run a Hi-GMAE clean TU graph-classification benchmark.

The official entrypoint performs representation pretraining and its official
10-fold SVM embedding evaluation.  This wrapper only selects documented
dataset presets, captures the fold mean/std printed by the official evaluator,
and writes a durable JSON artifact.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = ROOT / "external" / "benchmarks" / "Hi-GMAE"
DEFAULT_DATA_ROOT = ROOT / "data" / "TUDataset"
OFFICIAL_COMMIT = "69d8a7eefd666a593d0e30de04af922d20f551fe"

# PROTEINS, NCI1, ENZYMES, and IMDB-BINARY use their documented presets.  The
# five remaining TU chemistry datasets use the closest published preset
# (Mutagenicity).
PRESETS: dict[str, dict[str, str]] = {
    "PROTEINS": {
        "lr": "0.00015",
        "mask_rate": "0.6",
        "num_layers": "3",
        "coarse_layer": "2",
        "coarse_rate": "0.1",
        "recover_rate": "0.8",
        "replace_rate": "0.05",
        "alpha_l": "1",
        "batch_size": "32",
        "pooling": "max",
        "scheduler": "false",
    },
    "NCI1": {
        "lr": "0.0001",
        "mask_rate": "0.25",
        "num_layers": "3",
        "coarse_layer": "2",
        "coarse_rate": "0.2",
        "recover_rate": "0.5",
        "replace_rate": "0.1",
        "alpha_l": "2",
        "batch_size": "16",
        "pooling": "sum",
        "scheduler": "true",
    },
    "ENZYMES": {
        "lr": "0.00015",
        "mask_rate": "0.3",
        "num_layers": "2",
        "coarse_layer": "2",
        "coarse_rate": "0.1",
        "recover_rate": "0",
        "replace_rate": "0.05",
        "alpha_l": "1",
        "batch_size": "32",
        "pooling": "max",
        "scheduler": "false",
    },
    "IMDB-BINARY": {
        "lr": "0.00015",
        "mask_rate": "0.3",
        "num_layers": "1",
        "coarse_layer": "2",
        "coarse_rate": "0.3",
        "recover_rate": "0",
        "replace_rate": "0.05",
        "alpha_l": "1",
        "batch_size": "32",
        "pooling": "mean_max",
        "scheduler": "false",
    },
}
CHEMISTRY_PRESET = {
    "lr": "0.00015",
    "mask_rate": "0.5",
    "num_layers": "3",
    "coarse_layer": "2",
    "coarse_rate": "0.4",
    "recover_rate": "0",
    "replace_rate": "0.05",
    "alpha_l": "1",
    "batch_size": "32",
    "pooling": "max",
    "scheduler": "false",
}
CHEMISTRY_DATASETS = {"MUTAG", "PTC_MR", "BZR", "COX2", "DHFR"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dataset in PRESETS:
        preset = PRESETS[args.dataset]
        preset_source = f"official {args.dataset} preset"
    elif args.dataset in CHEMISTRY_DATASETS:
        preset = CHEMISTRY_PRESET
        preset_source = "official Mutagenicity preset (closest chemistry preset)"
    else:
        raise ValueError(f"No documented preset mapping for {args.dataset}")

    repo = args.repo.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / f"{args.dataset}.log"
    result_path = output_dir / f"{args.dataset}.json"

    command = [
        sys.executable,
        "main_graph.py",
        "--device", "0",
        "--data_root", str(args.data_root.resolve()),
        "--dataset", args.dataset,
        "--max_epoch", str(args.epochs),
        "--num_heads", "2",
        "--num_layers", preset["num_layers"],
        "--num_hidden", "512",
        "--lr", preset["lr"],
        "--weight_decay", "0",
        "--mask_rate", preset["mask_rate"],
        "--replace_rate", preset["replace_rate"],
        "--encoder", "gin",
        "--decoder", "gin",
        "--loss_fn", "sce",
        "--alpha_l", preset["alpha_l"],
        "--norm", "batchnorm",
        "--coarse_layer", preset["coarse_layer"],
        "--coarse_rate", preset["coarse_rate"],
        "--recover_rate", preset["recover_rate"],
        "--last_enc", "transformer",
        "--pe_dim", "10",
        "--pooling", preset["pooling"],
        "--batch_size", preset["batch_size"],
        "--seeds", str(args.seed),
    ]
    if preset["scheduler"] == "true":
        command.append("--scheduler")
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })

    started = time.time()
    output_lines: list[str] = []
    with log_path.open("w") as log_file:
        process = subprocess.Popen(
            command,
            cwd=repo,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            output_lines.append(line)
            log_file.write(line)
            log_file.flush()
            print(line, end="", flush=True)
        return_code = process.wait()

    output = "".join(output_lines)
    matches = re.findall(r"#Test_f1:\s*([0-9.]+)±([0-9.]+)", output)
    payload = {
        "dataset": args.dataset,
        "method": "Hi-GMAE",
        "venue": "WWW 2026",
        "official_repo": "https://github.com/LiuChuang0059/Hi-GMAE",
        "official_commit": OFFICIAL_COMMIT,
        "protocol": {
            "epochs": args.epochs,
            "encoder_seed": args.seed,
            "evaluation": "official shuffled stratified 10-fold SVM",
            "deviation": "population std across the 10 SVM test folds",
            "preset_source": preset_source,
            "preset": preset,
            "hidden_dim": 512,
            "fine_encoder": "GIN",
            "coarse_encoder": "graph transformer",
            "decoder": "GIN",
            "compatibility_changes": [
                "generic PyG TUDataset name support",
                "NumPy 2 / SciPy 1.13 removed-alias replacements",
            ],
        },
        "elapsed_seconds": time.time() - started,
        "return_code": return_code,
        "command": command,
    }
    if matches:
        mean, std = matches[-1]
        payload["mean_accuracy"] = float(mean)
        payload["population_std"] = float(std)

    result_path.write_text(json.dumps(payload, indent=2) + "\n")
    if return_code != 0:
        raise SystemExit(return_code)
    if not matches:
        raise RuntimeError("Official evaluator did not print a #Test_f1 result")


if __name__ == "__main__":
    main()
