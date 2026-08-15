#!/usr/bin/env python3
"""Run Soft-WL equal-initialization embedding-lr sweeps on best h/mask configs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


FALLBACK_BEST = {
    "MUTAG": {"h1": 4, "h2": 2, "mask": [5]},
    "PTC_MR": {"h1": 7, "h2": 4, "mask": [0, 1, 3, 10, 13]},
}

DEFAULT_SOFT_WL_LRS = [
    1.0e-5,
    3.0e-5,
    1.0e-4,
    3.0e-4,
    1.0e-3,
    3.0e-3,
    1.0e-2,
    3.0e-2,
    1.0e-1,
    3.0e-1,
]


def safe_name(name: str) -> str:
    return name.lower().replace("-", "_")


def mask_name(mask: list[int]) -> str:
    if not mask:
        return "no_mask"
    return "mask_" + "_".join(str(int(item)) for item in mask)


def lr_name(lr: float) -> str:
    return f"{float(lr):.12g}".replace("-", "m").replace("+", "").replace(".", "p")


def parse_cuda_devices(value: str) -> list[str]:
    value = value.strip()
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def format_float(value: float, digits: int = 4) -> str:
    if not math.isfinite(float(value)):
        return "NA"
    return f"{float(value):.{digits}f}"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_best_configs(path: Path, datasets: list[str]) -> dict[str, dict]:
    configs = {dataset: dict(FALLBACK_BEST[dataset]) for dataset in datasets}
    if not path.exists():
        return configs
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            dataset = row.get("dataset", "")
            if dataset not in configs:
                continue
            configs[dataset] = {
                "h1": int(row["h1"]),
                "h2": int(row["h2"]),
                "mask": [int(item) for item in json.loads(row["best_mask"])],
            }
    return configs


def load_summary_row(run_dir: Path, variant: str) -> dict:
    rows = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    for row in rows:
        if row["variant"] == variant:
            return row
    raise RuntimeError(f"missing {variant} row in {run_dir}")


def command_common(args: argparse.Namespace, dataset: str, run_name: str) -> list[str]:
    return [
        sys.executable,
        str(args.train_script),
        "--datasets",
        dataset,
        "--results-dir",
        str(args.results_dir),
        "--epochs",
        str(args.epochs),
        "--cv-folds",
        str(args.cv_folds),
        "--cv-protocol",
        args.cv_protocol,
        "--batch-size",
        str(args.batch_size),
        "--run-name",
        run_name,
        "--models",
        "gin",
        "--feature-policy",
        "gin-paper",
        "--pooling",
        "auto",
        "--hidden-dim",
        str(args.hidden_dim),
        "--num-layers",
        str(args.num_layers),
        "--dropout",
        str(args.dropout),
        "--lr",
        str(args.lr),
        "--lr-decay-step",
        str(args.lr_decay_step),
        "--lr-decay-gamma",
        str(args.lr_decay_gamma),
        "--weight-decay",
        str(args.weight_decay),
        "--seed",
        str(args.seed),
        "--no-figure4",
    ]


def append_mask_args(cmd: list[str], mask: list[int], name: str) -> None:
    cmd.extend(["--node-label-mask-name", name])
    if mask:
        cmd.extend(["--node-label-mask", *[str(int(item)) for item in mask]])


def run_command(args: argparse.Namespace, run_name: str, cmd: list[str], cuda_device: str | None) -> Path:
    run_dir = args.results_dir / run_name
    if (run_dir / "summary.json").exists() and not args.force:
        print(f"reusing {run_dir}", flush=True)
        return run_dir

    run_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if cuda_device is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
    if args.threads > 0:
        env["OMP_NUM_THREADS"] = str(args.threads)
        env["MKL_NUM_THREADS"] = str(args.threads)
        env["OPENBLAS_NUM_THREADS"] = str(args.threads)
    log_path = run_dir / "runner_subprocess.log"
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '')}\n")
        log.write(f"OMP_NUM_THREADS={env.get('OMP_NUM_THREADS', '')}\n")
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        subprocess.run(cmd, cwd=args.repo_root, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    return run_dir


def run_baseline(
    args: argparse.Namespace,
    dataset: str,
    mask: list[int],
    suffix: str,
    cuda_device: str | None,
) -> tuple[dict, Path]:
    name = mask_name(mask) if mask else "no_mask"
    run_name = f"{args.run_name}_{safe_name(dataset)}_baseline_{suffix}_{name}"
    cmd = command_common(args, dataset, run_name)
    cmd.extend(["--mode", "baseline"])
    append_mask_args(cmd, mask, name)
    run_dir = run_command(args, run_name, cmd, cuda_device)
    return load_summary_row(run_dir, "baseline"), run_dir


def run_soft_wlcl(
    args: argparse.Namespace,
    dataset: str,
    config: dict,
    lr: float,
    cuda_device: str | None,
) -> tuple[dict, Path, dict]:
    mask = list(config["mask"])
    name = mask_name(mask)
    run_name = f"{args.run_name}_{safe_name(dataset)}_soft_equal_lr_{lr_name(lr)}_{name}"
    cmd = command_common(args, dataset, run_name)
    cmd.extend(
        [
            "--mode",
            "wlcl",
            "--wl-orders",
            "1",
            "2",
            "--h1",
            str(config["h1"]),
            "--h2",
            str(config["h2"]),
            "--wl-match-mode",
            "soft",
            "--soft-wl-init-mode",
            args.soft_wl_init_mode,
            "--soft-wl-dim",
            str(args.soft_wl_dim),
            "--soft-wl-epochs",
            str(args.soft_wl_epochs),
            "--soft-wl-samples-per-graph",
            str(args.soft_wl_samples_per_graph),
            "--soft-wl-negatives",
            str(args.soft_wl_negatives),
            "--soft-wl-batch-size",
            str(args.soft_wl_batch_size),
            "--soft-wl-lr",
            str(lr),
            "--soft-wl-temperature",
            str(args.soft_wl_temperature),
            "--soft-wl-weight-decay",
            str(args.soft_wl_weight_decay),
            "--soft-wl-device",
            args.soft_wl_device,
            "--contrastive-weight",
            str(args.contrastive_weight),
        ]
    )
    append_mask_args(cmd, mask, name)
    run_dir = run_command(args, run_name, cmd, cuda_device)
    metadata_path = run_dir / f"wl_{safe_name(dataset)}.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return load_summary_row(run_dir, "wlcl"), run_dir, metadata


def soft_order_value(metadata: dict, order: int, key: str, default: float | int | str = ""):
    return metadata.get("soft_wl", {}).get("orders", {}).get(str(order), {}).get(key, default)


def summarize(rows: list[dict]) -> list[dict]:
    summaries = []
    for dataset in sorted({row["dataset"] for row in rows}):
        group = [row for row in rows if row["dataset"] == dataset]
        best = max(group, key=lambda row: (float(row["soft_equal_wlcl_acc"]), -float(row["soft_equal_wlcl_std"])))
        summaries.append(
            {
                "dataset": dataset,
                "h1": int(best["h1"]),
                "h2": int(best["h2"]),
                "mask": best["mask_labels"],
                "gin_baseline_acc": float(best["gin_baseline_acc"]),
                "gin_mask_acc": float(best["gin_mask_acc"]),
                "best_soft_wl_lr": float(best["soft_wl_lr"]),
                "best_soft_equal_wlcl_acc": float(best["soft_equal_wlcl_acc"]),
                "best_soft_equal_wlcl_std": float(best["soft_equal_wlcl_std"]),
                "best_minus_gin": float(best["soft_equal_minus_gin_baseline"]),
                "best_minus_gin_mask": float(best["soft_equal_minus_gin_mask"]),
            }
        )
    return summaries


def write_report(path: Path, args: argparse.Namespace, rows: list[dict], summaries: list[dict]) -> None:
    lines = [
        "# Soft-WL Equal-init Embedding-lr Sweep",
        "",
        f"- Init mode: `{args.soft_wl_init_mode}`",
        f"- Soft-WL lrs: {', '.join(format_float(lr, 5) for lr in args.soft_wl_lrs)}",
        f"- Epochs/folds/CV: {args.epochs}/{args.cv_folds}/{args.cv_protocol}",
        f"- Soft-WL dim/epochs/samples/negatives: {args.soft_wl_dim}/{args.soft_wl_epochs}/{args.soft_wl_samples_per_graph}/{args.soft_wl_negatives}",
        "",
        "## Summary",
        "",
        "| Dataset | h1 | h2 | Mask | GIN | GIN+mask | Best emb lr | Equal-init Soft WLCL | vs GIN | vs GIN+mask |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['dataset']} | {row['h1']} | {row['h2']} | {row['mask']} | "
            f"{row['gin_baseline_acc']:.4f} | {row['gin_mask_acc']:.4f} | {row['best_soft_wl_lr']:.5g} | "
            f"{row['best_soft_equal_wlcl_acc']:.4f} +/- {row['best_soft_equal_wlcl_std']:.4f} | "
            f"{row['best_minus_gin']:+.4f} | {row['best_minus_gin_mask']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## All Learning Rates",
            "",
            "| Dataset | emb lr | h1 | h2 | Mask | Soft WLCL | vs GIN | vs GIN+mask | 1-WL loss | 2-WL loss | Seconds |",
            "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {float(row['soft_wl_lr']):.5g} | {row['h1']} | {row['h2']} | "
            f"{row['mask_labels']} | {float(row['soft_equal_wlcl_acc']):.4f} +/- {float(row['soft_equal_wlcl_std']):.4f} | "
            f"{float(row['soft_equal_minus_gin_baseline']):+.4f} | {float(row['soft_equal_minus_gin_mask']):+.4f} | "
            f"{float(row['soft_wl_order1_final_loss']):.4f} | {float(row['soft_wl_order2_final_loss']):.4f} | "
            f"{float(row['train_seconds']):.1f} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--results-dir", type=Path, default=Path("results/gin_gine_wl"))
    parser.add_argument("--best-summary", type=Path, default=Path("results/gin_gine_wl/soft_best_h_previous_masks_5fold_50ep/soft_best_h_mask_summary.csv"))
    parser.add_argument("--run-name", type=str, default="soft_equal_init_best_h_mask_lr_sweep_5fold_50ep")
    parser.add_argument("--datasets", nargs="*", default=["MUTAG", "PTC_MR"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-protocol", choices=["nested", "paper"], default="nested")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr-decay-step", type=int, default=50)
    parser.add_argument("--lr-decay-gamma", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--soft-wl-lrs", nargs="*", type=float, default=DEFAULT_SOFT_WL_LRS)
    parser.add_argument("--soft-wl-init-mode", choices=["equal", "normal", "simplex", "orthogonal"], default="normal")
    parser.add_argument("--soft-wl-dim", type=int, default=128)
    parser.add_argument("--soft-wl-epochs", type=int, default=5)
    parser.add_argument("--soft-wl-samples-per-graph", type=int, default=64)
    parser.add_argument("--soft-wl-negatives", type=int, default=5)
    parser.add_argument("--soft-wl-batch-size", type=int, default=65536)
    parser.add_argument("--soft-wl-temperature", type=float, default=1.0)
    parser.add_argument("--soft-wl-weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--soft-wl-device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--contrastive-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cuda-devices", type=str, default="")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.repo_root = args.repo_root.resolve()
    args.results_dir = (args.repo_root / args.results_dir).resolve()
    args.best_summary = (args.repo_root / args.best_summary).resolve()
    args.train_script = args.repo_root / "scripts" / "train_gin_gine_wl_node_labels.py"
    parent_dir = args.results_dir / args.run_name
    parent_dir.mkdir(parents=True, exist_ok=True)

    configs = load_best_configs(args.best_summary, args.datasets)
    cuda_devices = parse_cuda_devices(args.cuda_devices)
    rows: list[dict] = []
    baselines: dict[str, dict] = {}
    baseline_dirs: dict[str, dict[str, str]] = {}

    for dataset in args.datasets:
        config = configs[dataset]
        mask = list(config["mask"])
        print(f"\n=== {dataset}: h1={config['h1']} h2={config['h2']} mask={mask} ===", flush=True)
        baseline_device = cuda_devices[0] if cuda_devices else None
        baseline_no_mask, baseline_no_mask_dir = run_baseline(args, dataset, [], "no_mask", baseline_device)
        baseline_mask, baseline_mask_dir = run_baseline(args, dataset, mask, "best_mask", baseline_device)
        baselines[dataset] = {"no_mask": baseline_no_mask, "mask": baseline_mask}
        baseline_dirs[dataset] = {
            "no_mask": str(baseline_no_mask_dir),
            "mask": str(baseline_mask_dir),
        }

        max_workers = max(1, min(int(args.workers), len(args.soft_wl_lrs)))
        print(
            f"{dataset}: running {len(args.soft_wl_lrs)} embedding-lr jobs with {max_workers} workers; "
            f"threads/job={args.threads}; cuda_devices={cuda_devices or ['inherited']}",
            flush=True,
        )
        futures = {}
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for lr_idx, lr in enumerate(args.soft_wl_lrs):
                cuda_device = cuda_devices[lr_idx % len(cuda_devices)] if cuda_devices else None
                print(f"{dataset}: submit soft embedding lr={lr:g} cuda={cuda_device}", flush=True)
                future = executor.submit(run_soft_wlcl, args, dataset, config, lr, cuda_device)
                futures[future] = (lr, cuda_device)
            for future in as_completed(futures):
                lr, cuda_device = futures[future]
                print(f"{dataset}: collect soft embedding lr={lr:g} cuda={cuda_device}", flush=True)
                wlcl, run_dir, metadata = future.result()
                row = {
                    "dataset": dataset,
                    "h1": int(config["h1"]),
                    "h2": int(config["h2"]),
                    "mask_labels": json.dumps(mask),
                    "soft_wl_init_mode": args.soft_wl_init_mode,
                    "soft_wl_lr": float(lr),
                    "gin_baseline_acc": float(baseline_no_mask["test_acc_mean"]),
                    "gin_baseline_std": float(baseline_no_mask["test_acc_std"]),
                    "gin_mask_acc": float(baseline_mask["test_acc_mean"]),
                    "gin_mask_std": float(baseline_mask["test_acc_std"]),
                    "soft_equal_wlcl_acc": float(wlcl["test_acc_mean"]),
                    "soft_equal_wlcl_std": float(wlcl["test_acc_std"]),
                    "soft_equal_minus_gin_baseline": float(wlcl["test_acc_mean"]) - float(baseline_no_mask["test_acc_mean"]),
                    "soft_equal_minus_gin_mask": float(wlcl["test_acc_mean"]) - float(baseline_mask["test_acc_mean"]),
                    "selected_graphs": int(wlcl["selected_graphs"]),
                    "max_nodes_selected": int(wlcl["max_nodes_selected"]),
                    "train_seconds": float(wlcl["train_seconds"]),
                    "soft_wl_order1_num_colors": int(soft_order_value(metadata, 1, "num_colors", 0)),
                    "soft_wl_order2_num_colors": int(soft_order_value(metadata, 2, "num_colors", 0)),
                    "soft_wl_order1_final_loss": float(soft_order_value(metadata, 1, "final_loss", math.nan)),
                    "soft_wl_order2_final_loss": float(soft_order_value(metadata, 2, "final_loss", math.nan)),
                    "soft_wl_order1_seconds": float(soft_order_value(metadata, 1, "seconds", math.nan)),
                    "soft_wl_order2_seconds": float(soft_order_value(metadata, 2, "seconds", math.nan)),
                    "run_dir": str(run_dir),
                    "gin_baseline_run_dir": baseline_dirs[dataset]["no_mask"],
                    "gin_mask_run_dir": baseline_dirs[dataset]["mask"],
                }
                rows.append(row)
                rows.sort(key=lambda item: (item["dataset"], float(item["soft_wl_lr"])))
                write_csv(parent_dir / "soft_equal_init_lr_results.partial.csv", rows)
                summaries = summarize(rows)
                write_csv(parent_dir / "soft_equal_init_lr_summary.partial.csv", summaries)

    summaries = summarize(rows)
    rows.sort(key=lambda item: (item["dataset"], float(item["soft_wl_lr"])))
    write_csv(parent_dir / "soft_equal_init_lr_results.csv", rows)
    write_csv(parent_dir / "soft_equal_init_lr_summary.csv", summaries)
    (parent_dir / "soft_equal_init_lr_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (parent_dir / "best_configs.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")
    write_report(parent_dir / "SOFT_EQUAL_INIT_LR_SWEEP_REPORT.md", args, rows, summaries)
    print(f"Saved results to {parent_dir / 'soft_equal_init_lr_results.csv'}")
    print(f"Saved summary to {parent_dir / 'soft_equal_init_lr_summary.csv'}")
    print(f"Saved report to {parent_dir / 'SOFT_EQUAL_INIT_LR_SWEEP_REPORT.md'}")


if __name__ == "__main__":
    main()
