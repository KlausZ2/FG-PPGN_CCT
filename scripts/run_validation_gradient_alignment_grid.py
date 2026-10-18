#!/usr/bin/env python3
"""Run node-addition validation-gradient alignment and paired controls in parallel."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "context_aware_wl" / "runs"
DEFAULT_DATASETS = (
    "MUTAG",
    "PTC_MR",
    "ENZYMES",
    "IMDB-BINARY",
    "COX2",
    "PROTEINS",
    "NCI1",
)


def threshold_tag(value: float) -> str:
    sign = "m" if value < 0.0 else "p"
    return f"{sign}{abs(value):.2f}".replace(".", "")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--edge-ratios", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    parser.add_argument(
        "--alignment-thresholds",
        nargs="+",
        type=float,
        default=[-0.10, -0.05, 0.0, 0.05, 0.10],
    )
    parser.add_argument("--cuda-devices", nargs="+", default=[str(index) for index in range(8)])
    parser.add_argument("--jobs-per-gpu", type=int, default=3)
    parser.add_argument("--cpu-threads-per-job", type=int, default=4)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--log-dir", type=Path, default=RUNS_DIR / "validation_gradient_grid_logs")
    parser.add_argument("--scope", choices=["encoder", "last_encoder"], default="encoder")
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--wl-iterations", type=int, default=3)
    parser.add_argument("--wl2-iterations", type=int, default=1)
    parser.add_argument("--max-wl-candidates-per-anchor", type=int, default=1)
    parser.add_argument("--max-wl-anchors-per-batch", type=int, default=0)
    parser.add_argument("--min-embedding-similarity", type=float, default=0.8)
    parser.add_argument("--min-wl-dissimilarity", type=float, default=0.5)
    parser.add_argument(
        "--include-controls",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also run one no-node-add baseline and one strict/no-alignment control per edge ratio.",
    )
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument(
        "--max-wall-seconds",
        type=float,
        default=0.0,
        help="Stop unfinished subprocesses at this wall-clock budget; 0 disables the limit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    deadline = (
        time.monotonic() + float(args.max_wall_seconds)
        if float(args.max_wall_seconds) > 0.0
        else None
    )
    aligned_jobs = [
        ("aligned", dataset.upper(), float(ratio), float(threshold))
        for dataset in args.datasets
        for ratio in args.edge_ratios
        for threshold in args.alignment_thresholds
    ]
    control_jobs = []
    if args.include_controls:
        control_jobs.extend(
            ("baseline", dataset.upper(), None, None) for dataset in args.datasets
        )
        control_jobs.extend(
            ("strict", dataset.upper(), float(ratio), None)
            for dataset in args.datasets
            for ratio in args.edge_ratios
        )
    # Start the largest datasets first to avoid leaving one long-running job at
    # the end. Existing completed runs are detected before reserving a GPU.
    priority = {
        "NCI1": 0,
        "PROTEINS": 1,
        "IMDB-BINARY": 2,
        "ENZYMES": 3,
        "COX2": 4,
        "PTC_MR": 5,
        "MUTAG": 6,
    }
    jobs = sorted(
        control_jobs + aligned_jobs,
        key=lambda job: (priority.get(job[1], 100), job[0] != "baseline", job[0], job[2] or 0.0, job[3] or 0.0),
    )
    slots: queue.Queue[str] = queue.Queue()
    # Round-robin the queue so adjacent conditions do not all land on one GPU;
    # this reduces the long-dataset tail when short and long jobs are mixed.
    for _ in range(max(1, int(args.jobs_per_gpu))):
        for device in args.cuda_devices:
            slots.put(str(device))

    def run_one(job: tuple[str, str, float | None, float | None]) -> dict:
        mode, dataset, ratio, threshold = job
        anchor_tag = (
            f"a{int(args.max_wl_anchors_per_batch)}"
            if int(args.max_wl_anchors_per_batch) > 0
            else ""
        )
        gate_tag = (
            f"jointsw_k{int(args.max_wl_candidates_per_anchor)}{anchor_tag}_"
            f"e{int(round(args.min_embedding_similarity * 100)):03d}_"
            f"w{int(round(args.min_wl_dissimilarity * 100)):03d}"
        )
        if mode == "baseline":
            run_name = f"node_add_hard_negative_formal_{dataset.lower()}_baseline"
        elif mode == "strict":
            assert ratio is not None
            run_name = (
                f"node_add_hard_negative_{gate_tag}_{dataset.lower()}_"
                f"edge{int(round(ratio * 100)):02d}"
            )
        else:
            assert ratio is not None and threshold is not None
            run_name = (
                f"node_add_valgrad_{gate_tag}_{dataset.lower()}_"
                f"edge{int(round(ratio * 100)):02d}_g{threshold_tag(threshold)}"
            )
        result_path = args.runs_dir / run_name / "context_aware_gnn_rows.json"
        log_path = args.log_dir / f"{run_name}.log"
        if result_path.exists() and not args.rerun:
            return {
                "run": run_name,
                "mode": mode,
                "dataset": dataset,
                "edge_ratio": ratio,
                "alignment_threshold": threshold,
                "status": "skipped",
                "returncode": 0,
                "log": str(log_path),
            }
        if deadline is not None and time.monotonic() >= deadline:
            return {
                "run": run_name,
                "mode": mode,
                "dataset": dataset,
                "edge_ratio": ratio,
                "alignment_threshold": threshold,
                "status": "not_started_timeout",
                "returncode": 124,
                "log": str(log_path),
            }
        device = slots.get()
        try:
            command = [
                sys.executable,
                str(ROOT / "scripts" / "run_node_addition_hard_negative_experiment.py"),
                "--dataset",
                dataset,
                "--candidates",
                str(args.candidates),
                "--wl-iterations",
                str(args.wl_iterations),
                "--wl2-iterations",
                str(args.wl2_iterations),
                "--max-wl-candidates-per-anchor",
                str(args.max_wl_candidates_per_anchor),
                "--max-wl-anchors-per-batch",
                str(args.max_wl_anchors_per_batch),
                "--min-embedding-similarity",
                str(args.min_embedding_similarity),
                "--min-wl-dissimilarity",
                str(args.min_wl_dissimilarity),
                "--validation-gradient-scope",
                args.scope,
                "--run-name",
                run_name,
                "--runs-dir",
                str(args.runs_dir),
            ]
            if ratio is not None:
                command.extend(["--edge-ratio", str(ratio)])
            if threshold is not None:
                command.extend(["--validation-gradient-threshold", str(threshold)])
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = device
            threads = str(max(1, int(args.cpu_threads_per_job)))
            environment["OMP_NUM_THREADS"] = threads
            environment["MKL_NUM_THREADS"] = threads
            environment["OPENBLAS_NUM_THREADS"] = threads
            environment["PYTHONUNBUFFERED"] = "1"
            with log_path.open("w", encoding="utf-8") as handle:
                try:
                    process = subprocess.run(
                        command,
                        cwd=ROOT,
                        env=environment,
                        stdout=handle,
                        stderr=subprocess.STDOUT,
                        check=False,
                        timeout=(
                            max(1.0, deadline - time.monotonic())
                            if deadline is not None
                            else None
                        ),
                    )
                except subprocess.TimeoutExpired:
                    handle.write("\nTIMEOUT: grid wall-clock budget exhausted\n")
                    return {
                        "run": run_name,
                        "mode": mode,
                        "dataset": dataset,
                        "edge_ratio": ratio,
                        "alignment_threshold": threshold,
                        "device": device,
                        "status": "timed_out",
                        "returncode": 124,
                        "log": str(log_path),
                    }
            status = "ok" if process.returncode == 0 and result_path.exists() else "failed"
            return {
                "run": run_name,
                "mode": mode,
                "dataset": dataset,
                "edge_ratio": ratio,
                "alignment_threshold": threshold,
                "device": device,
                "status": status,
                "returncode": int(process.returncode),
                "log": str(log_path),
            }
        finally:
            slots.put(device)

    maximum_workers = max(1, len(args.cuda_devices) * max(1, int(args.jobs_per_gpu)))
    records: list[dict] = []
    with ThreadPoolExecutor(max_workers=maximum_workers) as executor:
        futures = [executor.submit(run_one, job) for job in jobs]
        for future in as_completed(futures):
            record = future.result()
            records.append(record)
            print(json.dumps(record, sort_keys=True), flush=True)
    manifest = args.log_dir / "manifest.json"
    manifest.write_text(json.dumps(sorted(records, key=lambda row: row["run"]), indent=2), encoding="utf-8")
    failures = [record for record in records if record["status"] == "failed"]
    timeouts = [record for record in records if "timeout" in record["status"]]
    successful = [record for record in records if record["status"] in {"ok", "skipped"}]
    print(f"completed={len(successful)}/{len(records)} manifest={manifest}", flush=True)
    if failures:
        raise SystemExit(1)
    if timeouts:
        raise SystemExit(124)


if __name__ == "__main__":
    main()
