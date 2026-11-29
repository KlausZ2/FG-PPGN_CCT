from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = PROJECT_ROOT / "baseline_comparison" / "artifacts"
GNN_MODELS = ("gin_scratch", "attrmasking", "mgssl", "molclr_scratch", "molclr")
ALL_MODELS = (*GNN_MODELS, "dmpnn")
DEFAULT_DATASETS = ("bace", "bbbp", "tox21", "clintox", "hiv", "sider")


@dataclass
class Job:
    dataset: str
    model: str
    seed: int
    command: List[str]
    metrics: Path
    log: Path


def build_jobs(args: argparse.Namespace) -> List[Job]:
    jobs = []
    for dataset in args.datasets:
        for model in args.models:
            for seed in args.seeds:
                run_dir = ARTIFACT_ROOT / "runs" / dataset / model / f"seed_{seed}"
                metrics = run_dir / "metrics.json"
                if metrics.exists() and not args.force:
                    continue
                log = ARTIFACT_ROOT / "logs" / f"{dataset}__{model}__seed_{seed}.log"
                if model in GNN_MODELS:
                    command = [
                        sys.executable,
                        str(PROJECT_ROOT / "baseline_comparison" / "train_gnn.py"),
                        "--dataset",
                        dataset,
                        "--model",
                        model,
                        "--seed",
                        str(seed),
                        "--epochs",
                        str(args.epochs),
                        "--min-epochs",
                        str(args.min_epochs),
                        "--early-stopping-patience",
                        str(args.patience),
                        "--batch-size",
                        str(args.batch_size),
                        "--workers",
                        str(args.workers),
                    ]
                else:
                    command = [
                        sys.executable,
                        str(PROJECT_ROOT / "baseline_comparison" / "train_dmpnn.py"),
                        "--dataset",
                        dataset,
                        "--seed",
                        str(seed),
                        "--epochs",
                        str(args.dmpnn_epochs),
                        "--batch-size",
                        str(args.batch_size),
                        "--workers",
                        str(args.workers),
                    ]
                if args.force:
                    command.append("--force")
                jobs.append(Job(dataset, model, seed, command, metrics, log))
    # Small datasets first exposes compatibility issues quickly; HIV runs last.
    size_order = {"bace": 0, "clintox": 1, "sider": 2, "bbbp": 3, "tox21": 4, "hiv": 5}
    jobs.sort(key=lambda job: (size_order.get(job.dataset, 99), job.model, job.seed))
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=list(GNN_MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--gpus", nargs="+", type=int, default=list(range(8)))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--dmpnn-epochs", type=int, default=30)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    jobs = build_jobs(args)
    (ARTIFACT_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    print(f"queued={len(jobs)} gpus={args.gpus}", flush=True)
    active = {}
    failures = []
    completed = 0
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "MPLCONFIGDIR": "/tmp/wl_baseline_matplotlib",
        }
    )

    while jobs or active:
        for gpu in args.gpus:
            if gpu in active or not jobs:
                continue
            job = jobs.pop(0)
            command = list(job.command)
            if job.model in GNN_MODELS:
                command.extend(("--device", f"cuda:{gpu}"))
            else:
                command.extend(("--gpu", str(gpu)))
            job.log.parent.mkdir(parents=True, exist_ok=True)
            handle = job.log.open("w", encoding="utf-8")
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdout=handle,
                stderr=subprocess.STDOUT,
                env=env,
            )
            active[gpu] = (process, job, handle, time.time())
            print(
                f"START gpu={gpu} pid={process.pid} {job.dataset}/{job.model}/seed_{job.seed}",
                flush=True,
            )

        time.sleep(3)
        for gpu, (process, job, handle, started) in list(active.items()):
            status = process.poll()
            if status is None:
                continue
            handle.close()
            elapsed = time.time() - started
            valid = status == 0 and job.metrics.exists()
            if valid:
                completed += 1
                result = json.loads(job.metrics.read_text(encoding="utf-8"))
                print(
                    f"DONE gpu={gpu} seconds={elapsed:.1f} "
                    f"{job.dataset}/{job.model}/seed_{job.seed} "
                    f"auc={result['test_roc_auc']:.6f}",
                    flush=True,
                )
            else:
                failures.append(
                    {
                        "dataset": job.dataset,
                        "model": job.model,
                        "seed": job.seed,
                        "exit_code": status,
                        "log": str(job.log),
                    }
                )
                print(
                    f"FAIL gpu={gpu} exit={status} {job.dataset}/{job.model}/seed_{job.seed} "
                    f"log={job.log}",
                    flush=True,
                )
            del active[gpu]

    summary = {"completed": completed, "failures": failures}
    print(json.dumps(summary, indent=2), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
