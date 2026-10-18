#!/usr/bin/env python3
"""Validation-selected regularization search for PTC_MR CA-WL + GenHN.

The search has two stages:

1. At the current 128-wide, 3-layer architecture, evaluate the requested
   dropout x weight-decay grid plus the unregularized control.
2. Keep the validation-best regularization pair and compare three smaller
   architectures (64x2, 64x3, and 128x2).

Every candidate uses the complete ``run_ca_gnn_best.py`` profile.  Test and
OOF metrics are saved for reporting, but candidate selection uses validation
accuracy only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import shlex
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "context_aware_wl/run_ca_gnn_best.py"
DIAGNOSTICS = ROOT / "scripts/plot_ca_gnn_classification_diagnostics.py"
CURRENT_CONFIG = ROOT / "configs/ca_gnn_current.csv"
DATASET = "PTC_MR"
CONFIG_COLUMNS = (
    "dataset",
    "best_model",
    "fusion",
    "hidden_dim",
    "num_layers",
    "dropout",
    "sortpool_k",
    "context_variant",
    "config_rank",
    "h1",
    "h2",
    "mask",
    "weight_1wl",
    "hard_blend",
    "gamma",
    "wl2_pair_mode",
)


@dataclass(frozen=True)
class Candidate:
    stage: str
    hidden_dim: int
    num_layers: int
    dropout: float
    weight_decay: float

    @property
    def name(self) -> str:
        def token(value: float) -> str:
            return f"{value:.0e}".replace("-", "m").replace("+", "p")

        dropout = str(self.dropout).replace(".", "p")
        return (
            f"h{self.hidden_dim}_l{self.num_layers}_d{dropout}_"
            f"wd{token(self.weight_decay)}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/ptc_mr_regularization_search_20261005",
    )
    parser.add_argument("--python", type=Path, default=ROOT / ".venv/bin/python")
    parser.add_argument("--devices", nargs="+", default=["6", "7"])
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--omp-threads", type=int, default=2)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument(
        "--skip-diagnostics",
        action="store_true",
        help="Do not draw final curves/confusion/R-WL figures.",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.jobs > len(args.devices):
        parser.error("--jobs cannot exceed the number of --devices")
    return args


def read_current_ptc_config() -> dict[str, str]:
    with CURRENT_CONFIG.open(newline="", encoding="utf-8") as handle:
        matches = [row for row in csv.DictReader(handle) if row["dataset"].upper() == DATASET]
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one {DATASET} row in {CURRENT_CONFIG}")
    return matches[0]


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | tuple[str, ...] | None = None) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fields: list[str] = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
        fieldnames = fields
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def candidate_config_path(output_dir: Path, candidate: Candidate) -> Path:
    return output_dir / "candidate_configs" / f"{candidate.name}.csv"


def task_run_dir(output_dir: Path, candidate: Candidate) -> Path:
    return output_dir / "tasks" / candidate.name / "ptc_mr"


def result_path(output_dir: Path, candidate: Candidate) -> Path:
    return task_run_dir(output_dir, candidate) / "context_aware_gnn_rows.json"


def materialize_candidate_config(
    output_dir: Path,
    base: dict[str, str],
    candidate: Candidate,
) -> Path:
    row = dict(base)
    row["hidden_dim"] = str(candidate.hidden_dim)
    row["num_layers"] = str(candidate.num_layers)
    row["dropout"] = str(candidate.dropout)
    path = candidate_config_path(output_dir, candidate)
    write_csv(path, [row], CONFIG_COLUMNS)
    return path


def parse_best_epochs(record: dict) -> list[int]:
    plot_path = Path(record["learning_curve_plot"])
    curves = sorted(plot_path.parent.glob("*fold*.csv"))
    epochs: list[int] = []
    for path in curves:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            continue
        # Training replaces the checkpoint on >= best validation accuracy, so
        # the last occurrence of the maximum is the selected epoch.
        values = [float(row["val_acc"]) for row in rows]
        best_index = max(range(len(values)), key=lambda index: (values[index], index))
        epochs.append(int(float(rows[best_index]["epoch"])))
    return epochs


def load_result(output_dir: Path, candidate: Candidate) -> dict | None:
    path = result_path(output_dir, candidate)
    if not path.exists():
        return None
    records = json.loads(path.read_text(encoding="utf-8"))
    if len(records) != 1:
        raise RuntimeError(f"expected one result in {path}, found {len(records)}")
    record = dict(records[0])
    matrix_payload = json.loads(record["confusion_matrix"])
    matrix = matrix_payload["matrix"]
    correct = sum(matrix[index][index] for index in range(len(matrix)))
    total = sum(sum(row) for row in matrix)
    record.update(
        {
            "search_stage": candidate.stage,
            "candidate": candidate.name,
            "hidden_dim": candidate.hidden_dim,
            "num_layers": candidate.num_layers,
            "dropout": candidate.dropout,
            "weight_decay": candidate.weight_decay,
            "dropout_scope": "GNN layers and classifier head",
            "oof_accuracy": correct / total,
            "best_epochs_per_fold": json.dumps(parse_best_epochs(record)),
            "result_path": str(path.resolve()),
        }
    )
    return record


def command_for(
    args: argparse.Namespace,
    candidate: Candidate,
    config_path: Path,
) -> list[str]:
    return [
        str(args.python),
        "-u",
        str(RUNNER),
        "--datasets",
        DATASET,
        "--best-gnn-config-csv",
        str(config_path),
        "--weight-decay",
        str(candidate.weight_decay),
        "--runs-dir",
        str(args.output_dir / "tasks" / candidate.name),
        "--run-name",
        "ptc_mr",
        "--seed",
        str(args.seed),
        "--epochs",
        str(args.epochs),
        "--cv-folds",
        str(args.cv_folds),
        "--jobs",
        "1",
    ]


def run_candidate(
    args: argparse.Namespace,
    base: dict[str, str],
    candidate: Candidate,
    device: str,
) -> dict:
    existing = load_result(args.output_dir, candidate)
    if existing is not None and not args.rerun:
        existing["task_status"] = "reused"
        existing["cuda_device"] = device
        return existing

    config_path = materialize_candidate_config(args.output_dir, base, candidate)
    command = command_for(args, candidate, config_path)
    log_path = args.output_dir / "logs" / f"{candidate.name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    task_dir = args.output_dir / "tasks" / candidate.name
    task_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "candidate": asdict(candidate),
        "dropout_scope": "GNN layers and classifier head",
        "cuda_device": device,
        "command": command,
        "config_csv": str(config_path.resolve()),
        "log": str(log_path.resolve()),
    }
    (task_dir / "task_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = device
    env["OMP_NUM_THREADS"] = str(args.omp_threads)
    env["MKL_NUM_THREADS"] = str(args.omp_threads)
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if process.returncode != 0:
        raise RuntimeError(f"{candidate.name} failed with rc={process.returncode}; log={log_path}")
    record = load_result(args.output_dir, candidate)
    if record is None:
        raise RuntimeError(f"{candidate.name} produced no result; log={log_path}")
    record["task_status"] = "ok"
    record["task_seconds"] = time.time() - started
    record["cuda_device"] = device
    record["task_log"] = str(log_path.resolve())
    return record


def validation_key(row: dict) -> tuple[float, float, int, str]:
    return (
        -float(row["val_acc_mean"]),
        float(row["val_acc_std"]),
        int(row["hidden_dim"]) * int(row["num_layers"]),
        str(row["candidate"]),
    )


def ranked(rows: list[dict]) -> list[dict]:
    ordered = sorted(rows, key=validation_key)
    output: list[dict] = []
    for index, row in enumerate(ordered, start=1):
        output.append({**row, "validation_rank": index})
    return output


def save_partial(output_dir: Path, rows: list[dict], failures: list[dict]) -> None:
    ordered = ranked(rows)
    write_csv(output_dir / "candidate_results.partial.csv", ordered)
    (output_dir / "candidate_results.partial.json").write_text(
        json.dumps(ordered, indent=2), encoding="utf-8"
    )
    (output_dir / "failures.partial.json").write_text(
        json.dumps(failures, indent=2), encoding="utf-8"
    )


def run_stage(
    args: argparse.Namespace,
    base: dict[str, str],
    candidates: list[Candidate],
    accumulated_rows: list[dict],
    accumulated_failures: list[dict],
) -> list[dict]:
    slots: queue.Queue[str] = queue.Queue()
    for device in args.devices[: args.jobs]:
        slots.put(device)

    def with_slot(candidate: Candidate) -> tuple[dict | None, str, str | None]:
        device = slots.get()
        try:
            return run_candidate(args, base, candidate, device), device, None
        except Exception as exc:  # finish independent candidates before reporting
            return None, device, str(exc)
        finally:
            slots.put(device)

    stage_rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(with_slot, candidate): candidate for candidate in candidates}
        for future in as_completed(futures):
            candidate = futures[future]
            record, device, error = future.result()
            if record is None:
                failure = {"candidate": candidate.name, "device": device, "error": error}
                accumulated_failures.append(failure)
                print(f"{candidate.name}: FAILED on GPU {device}: {error}", flush=True)
            else:
                stage_rows.append(record)
                accumulated_rows.append(record)
                print(
                    f"{candidate.name}: {record['task_status']} GPU {device}; "
                    f"val={float(record['val_acc_mean']):.4f}±{float(record['val_acc_std']):.4f}; "
                    f"test={float(record['test_acc_mean']):.4f}",
                    flush=True,
                )
            save_partial(args.output_dir, accumulated_rows, accumulated_failures)
    return stage_rows


def write_best_config(
    output_dir: Path,
    base: dict[str, str],
    best: dict,
) -> Path:
    row = dict(base)
    row["hidden_dim"] = str(best["hidden_dim"])
    row["num_layers"] = str(best["num_layers"])
    row["dropout"] = str(best["dropout"])
    row["weight_decay"] = str(best["weight_decay"])
    path = output_dir / "best_config.csv"
    # The standard CA-GNN loader consumes the architecture/context columns and
    # ignores the extra record-only weight_decay column.  The reproduction
    # command below also passes weight decay explicitly on the CLI.
    write_csv(path, [row], CONFIG_COLUMNS + ("weight_decay",))
    return path


def write_reproduction_command(
    args: argparse.Namespace,
    best: dict,
    best_config_path: Path,
) -> tuple[Path, list[str]]:
    command = [
        str(args.python),
        "-u",
        str(RUNNER),
        "--datasets",
        DATASET,
        "--best-gnn-config-csv",
        str(best_config_path),
        "--weight-decay",
        str(best["weight_decay"]),
        "--runs-dir",
        str(args.output_dir / "reproduction"),
        "--run-name",
        "ptc_mr",
        "--seed",
        str(args.seed),
        "--epochs",
        str(args.epochs),
        "--cv-folds",
        str(args.cv_folds),
        "--jobs",
        "1",
    ]
    path = args.output_dir / "reproduce_best_command.txt"
    path.write_text(shlex.join(command) + "\n", encoding="utf-8")
    return path, command


def write_report(
    args: argparse.Namespace,
    rows: list[dict],
    best: dict,
    grid_best: dict,
    best_config_path: Path,
    reproduction_path: Path,
    reproduction_command: list[str],
) -> Path:
    ordered = ranked(rows)
    control = next(row for row in rows if row["search_stage"] == "control")
    delta_val = float(best["val_acc_mean"]) - float(control["val_acc_mean"])
    delta_test = float(best["test_acc_mean"]) - float(control["test_acc_mean"])
    lines = [
        "# PTC_MR Regularization Search",
        "",
        "## Selection rule",
        "",
        f"- Model: DGCNN backbone + CA-WL + GenHN (full current profile)",
        f"- Evaluation: {args.cv_folds}-fold nested CV, {args.epochs} epochs/fold, seed {args.seed}",
        "- Hyperparameters are selected only by mean validation accuracy; test/OOF metrics are not used for ranking.",
        "- Ties are resolved by lower validation standard deviation, then lower hidden_dim × num_layers.",
        "- Each fold's test prediction comes from the last epoch attaining that fold's best validation accuracy.",
        "- The configured dropout is applied after every GNN layer and in the classifier head.",
        "",
        "## Search design",
        "",
        "1. Current architecture (hidden=128, layers=3): dropout ∈ {0.1, 0.3, 0.5} × "
        "weight decay ∈ {1e-5, 1e-4, 5e-4, 1e-3}, plus the original wd=0 control.",
        "2. At the validation-best regularization pair, compare smaller architectures: "
        "64×2, 64×3, and 128×2.",
        "",
        "## Best validation-selected configuration",
        "",
        f"- hidden_dim: **{best['hidden_dim']}**",
        f"- num_layers: **{best['num_layers']}**",
        f"- dropout (GNN + classifier head): **{best['dropout']}**",
        f"- weight_decay: **{best['weight_decay']}**",
        f"- validation accuracy: **{100 * float(best['val_acc_mean']):.2f}% ± "
        f"{100 * float(best['val_acc_std']):.2f}%**",
        f"- mean fold test accuracy: **{100 * float(best['test_acc_mean']):.2f}% ± "
        f"{100 * float(best['test_acc_std']):.2f}%**",
        f"- pooled OOF accuracy: **{100 * float(best['oof_accuracy']):.2f}%**",
        f"- selected epochs by fold: `{best['best_epochs_per_fold']}`",
        f"- configuration record: `{best_config_path.name}` and `best_hyperparameters.json`",
        f"- exact reproduction command: `{reproduction_path.name}`",
        "",
        "```bash",
        shlex.join(reproduction_command),
        "```",
        "",
        "## Comparison with current control",
        "",
        f"- Control validation: {100 * float(control['val_acc_mean']):.2f}% ± "
        f"{100 * float(control['val_acc_std']):.2f}%",
        f"- Validation change: {100 * delta_val:+.2f} percentage points",
        f"- Test change (reported after selection): {100 * delta_test:+.2f} percentage points",
        f"- Grid-stage winner before capacity reduction: hidden={grid_best['hidden_dim']}, "
        f"layers={grid_best['num_layers']}, dropout={grid_best['dropout']}, "
        f"weight_decay={grid_best['weight_decay']}",
        "",
        "## All candidates (validation-ranked)",
        "",
        "| Rank | Stage | Hidden | Layers | Dropout | Weight decay | Validation | Test | OOF | Best epochs |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in ordered:
        lines.append(
            f"| {row['validation_rank']} | {row['search_stage']} | {row['hidden_dim']} | "
            f"{row['num_layers']} | {row['dropout']} | {float(row['weight_decay']):.0e} | "
            f"{100 * float(row['val_acc_mean']):.2f}% ± {100 * float(row['val_acc_std']):.2f}% | "
            f"{100 * float(row['test_acc_mean']):.2f}% ± {100 * float(row['test_acc_std']):.2f}% | "
            f"{100 * float(row['oof_accuracy']):.2f}% | `{row['best_epochs_per_fold']}` |"
        )
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "- `candidate_results.csv/json`: every candidate and its metrics",
            "- `best_hyperparameters.json`: selection record and exact source artifact paths",
            "- `best_config.csv`: reusable CA-GNN configuration row, including the recorded weight decay",
            "- `reproduce_best_command.txt`: complete command (weight decay is also passed explicitly)",
            "- `candidate_configs/`: exact architecture configuration for every task",
            "- `tasks/`: raw five-fold run outputs, learning curves, and OOF predictions",
            "- `logs/`: stdout/stderr for every candidate",
            "- `diagnostics/ptc_mr/`: final curves, confusion matrices, graph-size matrices, and R-WL matrix",
        ]
    )
    path = args.output_dir / "PTC_MR_REGULARIZATION_REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def draw_diagnostics(args: argparse.Namespace, best: dict) -> None:
    winning_run = Path(best["result_path"]).parent
    command = [
        str(args.python),
        str(DIAGNOSTICS),
        "--run-dir",
        str(winning_run),
        "--datasets",
        DATASET,
        "--output-dir",
        str(args.output_dir / "diagnostics"),
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    generated_report = winning_run / "DIAGNOSTICS_REPORT.md"
    if generated_report.exists():
        shutil.copyfile(generated_report, args.output_dir / "BEST_DIAGNOSTICS_REPORT.md")


def main() -> None:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = read_current_ptc_config()
    if int(base["hidden_dim"]) != 128 or int(base["num_layers"]) != 3:
        raise RuntimeError(
            "this staged search assumes the current PTC_MR architecture is hidden=128, layers=3"
        )

    dropouts = (0.1, 0.3, 0.5)
    weight_decays = (1.0e-5, 1.0e-4, 5.0e-4, 1.0e-3)
    first_stage = [Candidate("control", 128, 3, 0.3, 0.0)]
    first_stage.extend(
        Candidate("regularization_grid", 128, 3, dropout, weight_decay)
        for dropout in dropouts
        for weight_decay in weight_decays
    )
    metadata = {
        "dataset": DATASET,
        "model_condition": "DGCNN backbone + CA-WL + GenHN",
        "epochs": args.epochs,
        "cv_folds": args.cv_folds,
        "cv_protocol": "nested",
        "seed": args.seed,
        "selection_metric": "val_acc_mean",
        "selection_uses_test": False,
        "dropout_scope": "GNN layers and classifier head",
        "devices": args.devices[: args.jobs],
        "stage_1": [asdict(candidate) for candidate in first_stage],
        "source_config": str(CURRENT_CONFIG.resolve()),
    }
    (args.output_dir / "search_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    rows: list[dict] = []
    failures: list[dict] = []
    print(
        f"Stage 1: {len(first_stage)} candidates on GPUs {args.devices[:args.jobs]}",
        flush=True,
    )
    first_rows = run_stage(args, base, first_stage, rows, failures)
    if failures or len(first_rows) != len(first_stage):
        raise RuntimeError(f"stage 1 incomplete; see {args.output_dir / 'failures.partial.json'}")

    grid_rows = [row for row in first_rows if row["search_stage"] == "regularization_grid"]
    grid_best = min(grid_rows, key=validation_key)
    best_dropout = float(grid_best["dropout"])
    best_weight_decay = float(grid_best["weight_decay"])
    second_stage = [
        Candidate("capacity_reduction", hidden, layers, best_dropout, best_weight_decay)
        for hidden, layers in ((64, 2), (64, 3), (128, 2))
    ]
    metadata["grid_validation_winner"] = {
        key: grid_best[key]
        for key in (
            "candidate",
            "hidden_dim",
            "num_layers",
            "dropout",
            "weight_decay",
            "val_acc_mean",
            "val_acc_std",
        )
    }
    metadata["stage_2"] = [asdict(candidate) for candidate in second_stage]
    (args.output_dir / "search_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(
        f"Stage 2: validation-best regularization dropout={best_dropout}, "
        f"weight_decay={best_weight_decay}; {len(second_stage)} smaller architectures",
        flush=True,
    )
    second_rows = run_stage(args, base, second_stage, rows, failures)
    if failures or len(second_rows) != len(second_stage):
        raise RuntimeError(f"stage 2 incomplete; see {args.output_dir / 'failures.partial.json'}")

    ordered = ranked(rows)
    write_csv(args.output_dir / "candidate_results.csv", ordered)
    (args.output_dir / "candidate_results.json").write_text(
        json.dumps(ordered, indent=2), encoding="utf-8"
    )
    best = ordered[0]
    best_config_path = write_best_config(args.output_dir, base, best)
    reproduction_path, reproduction_command = write_reproduction_command(
        args, best, best_config_path
    )
    best_payload = {
        "selection_metric": "val_acc_mean",
        "selection_uses_test": False,
        "tie_breakers": ["lower val_acc_std", "lower hidden_dim * num_layers"],
        "dataset": DATASET,
        "model_condition": "DGCNN backbone + CA-WL + GenHN",
        "hidden_dim": int(best["hidden_dim"]),
        "num_layers": int(best["num_layers"]),
        "dropout": float(best["dropout"]),
        "dropout_scope": best["dropout_scope"],
        "weight_decay": float(best["weight_decay"]),
        "val_acc_mean": float(best["val_acc_mean"]),
        "val_acc_std": float(best["val_acc_std"]),
        "test_acc_mean": float(best["test_acc_mean"]),
        "test_acc_std": float(best["test_acc_std"]),
        "oof_accuracy": float(best["oof_accuracy"]),
        "best_epochs_per_fold": json.loads(best["best_epochs_per_fold"]),
        "config_csv": str(best_config_path.resolve()),
        "reproduce_command_file": str(reproduction_path.resolve()),
        "reproduce_command": reproduction_command,
        "raw_result": best["result_path"],
    }
    (args.output_dir / "best_hyperparameters.json").write_text(
        json.dumps(best_payload, indent=2), encoding="utf-8"
    )
    report_path = write_report(
        args,
        rows,
        best,
        grid_best,
        best_config_path,
        reproduction_path,
        reproduction_command,
    )
    if not args.skip_diagnostics:
        draw_diagnostics(args, best)
    print(
        f"BEST: hidden={best['hidden_dim']} layers={best['num_layers']} "
        f"dropout={best['dropout']} wd={best['weight_decay']} "
        f"val={float(best['val_acc_mean']):.4f}±{float(best['val_acc_std']):.4f}; "
        f"report={report_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
