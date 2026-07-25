#!/usr/bin/env python3
"""Launch context-aware WL-SVM hyperparameter searches on other datasets.

The launched jobs are independent background processes. They intentionally live
under ``context_aware_wl/`` and avoid touching the original scripts.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import argparse
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "context_aware_wl" / "hunt_mutag_graphcl.py"
RUN_ROOT = ROOT / "context_aware_wl" / "runs"


@dataclass(frozen=True)
class JobSpec:
    dataset: str
    gpu: str
    max_h1: int
    max_h2: int
    hard_top_k: int
    random_masks: int
    random_mask_max_size: int
    include_singletons: bool = False
    include_pairs: bool = False
    variants: tuple[str, ...] = ("ca_random_graph", "ca_cooccur_graph", "ca_tfidf_cooccur", "ca_cooccur_blend")
    weights: tuple[str, ...] = ("0", "0.25", "0.5", "0.75", "1")
    gammas: tuple[str, ...] = ("0.5", "1", "2")
    c_values: tuple[str, ...] = ("0.1", "1", "10", "100")
    context_blends: tuple[str, ...] = ("0", "0.25", "0.5")
    soft_epochs: int = 5
    soft_samples: int = 64


def build_command(job: JobSpec, run_name: str, seed: int) -> list[str]:
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--dataset",
        job.dataset,
        "--target",
        "0",
        "--run-name",
        run_name,
        "--seed",
        str(seed),
        "--max-h1",
        str(job.max_h1),
        "--max-h2",
        str(job.max_h2),
        "--hard-top-k",
        str(job.hard_top_k),
        "--weights",
        *job.weights,
        "--gammas",
        *job.gammas,
        "--C-values",
        *job.c_values,
        "--variants",
        *job.variants,
        "--context-blends",
        *job.context_blends,
        "--random-masks",
        str(job.random_masks),
        "--random-mask-max-size",
        str(job.random_mask_max_size),
        "--soft-wl-epochs",
        str(job.soft_epochs),
        "--soft-wl-samples-per-graph",
        str(job.soft_samples),
        "--soft-wl-device",
        "cuda",
    ]
    if job.include_singletons:
        cmd.append("--include-singleton-masks")
    if job.include_pairs:
        cmd.append("--include-pair-masks")
    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--batch-suffix", type=str, default="")
    parser.add_argument("--extra-random", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    suffix = f"_{args.batch_suffix}" if args.batch_suffix else ""
    batch_name = time.strftime(f"other_datasets_context_svm{suffix}_%Y%m%d_%H%M%S")
    batch_dir = RUN_ROOT / batch_name
    batch_dir.mkdir(parents=True, exist_ok=True)

    if args.extra_random:
        jobs = [
            JobSpec("PTC_MR", "2", max_h1=8, max_h2=5, hard_top_k=14, random_masks=24, random_mask_max_size=7),
            JobSpec("BZR", "3", max_h1=8, max_h2=5, hard_top_k=14, random_masks=28, random_mask_max_size=8),
            JobSpec("COX2", "4", max_h1=8, max_h2=5, hard_top_k=14, random_masks=24, random_mask_max_size=7),
            JobSpec("DHFR", "5", max_h1=7, max_h2=4, hard_top_k=14, random_masks=28, random_mask_max_size=8),
            JobSpec("ENZYMES", "6", max_h1=7, max_h2=4, hard_top_k=12, random_masks=12, random_mask_max_size=3),
        ]
    else:
        jobs = [
        JobSpec("PTC_MR", "2", max_h1=8, max_h2=5, hard_top_k=20, random_masks=12, random_mask_max_size=5, include_singletons=True),
        JobSpec("BZR", "3", max_h1=8, max_h2=5, hard_top_k=20, random_masks=16, random_mask_max_size=6),
        JobSpec("COX2", "4", max_h1=8, max_h2=5, hard_top_k=16, random_masks=10, random_mask_max_size=5),
        JobSpec("DHFR", "5", max_h1=7, max_h2=4, hard_top_k=16, random_masks=16, random_mask_max_size=6),
        JobSpec("ENZYMES", "6", max_h1=7, max_h2=4, hard_top_k=16, random_masks=6, random_mask_max_size=2),
        JobSpec(
            "IMDB-BINARY",
            "7",
            max_h1=4,
            max_h2=2,
            hard_top_k=8,
            random_masks=0,
            random_mask_max_size=0,
            variants=("ca_random_graph", "ca_cooccur_graph"),
            weights=("0", "0.5", "1"),
            gammas=("0.5", "1", "2"),
            c_values=("0.1", "1", "10"),
            context_blends=("0", "0.5"),
            soft_epochs=3,
            soft_samples=32,
        ),
        ]

    launched = []
    for job in jobs:
        run_name = f"{batch_name}_{job.dataset.lower().replace('-', '_')}"
        run_dir = RUN_ROOT / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd = build_command(job, run_name, args.seed)
        log_path = batch_dir / f"{job.dataset.lower().replace('-', '_')}.log"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = job.gpu
        env["OMP_NUM_THREADS"] = "12"
        env["MKL_NUM_THREADS"] = "12"
        env["OPENBLAS_NUM_THREADS"] = "12"
        with log_path.open("w", encoding="utf-8") as log:
            log.write(f"CUDA_VISIBLE_DEVICES={job.gpu}\n")
            log.write(" ".join(cmd) + "\n\n")
            log.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        launched.append(
            {
                "dataset": job.dataset,
                "pid": proc.pid,
                "gpu": job.gpu,
                "run_name": run_name,
                "run_dir": str(run_dir),
                "log": str(log_path),
                "cmd": cmd,
            }
        )

    manifest = batch_dir / "launch_manifest.json"
    manifest.write_text(json.dumps(launched, indent=2), encoding="utf-8")
    print(f"Launched {len(launched)} context-aware WL-SVM searches")
    print(f"Batch dir: {batch_dir}")
    print(f"Manifest: {manifest}")
    for item in launched:
        print(f"{item['dataset']}: pid={item['pid']} gpu={item['gpu']} log={item['log']}")


if __name__ == "__main__":
    main()
