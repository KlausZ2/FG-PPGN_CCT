#!/usr/bin/env python3
"""Paired ordered/unordered 2-WL experiment using the current CA-GNN profile."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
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
NODE_ADD_ANCHOR_CAPS = {"ENZYMES": 8, "IMDB-BINARY": 8, "PROTEINS": 4, "NCI1": 1}


def slug(name):
    return name.lower().replace("-", "_")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(out, manifest):
    rows = []
    folds = []
    augmented = manifest.get("generative_negative_augmentation", False)
    baseline_dir = manifest.get("baseline_run_dir")
    for dataset in manifest["datasets"]:
        records = {}
        paths = {}
        for mode in ("ordered", "unordered"):
            folder = out / mode / slug(dataset)
            result = folder / "context_aware_gnn_rows.json"
            if not result.exists():
                break
            payload = json.loads(result.read_text())
            if len(payload) != 1 or payload[0]["wl2_pair_mode"] != mode:
                raise RuntimeError(f"Unexpected result: {result}")
            records[mode] = payload[0]
            paths[mode] = folder
        if len(records) != 2:
            continue
        configs = [json.loads((paths[m] / "run_args.json").read_text()) for m in records]
        differences = [k for k in configs[0] if configs[0][k] != configs[1][k]]
        assert set(differences) == {"wl2_pair_mode", "runs_dir"}, differences
        predictions = {}
        for mode, record in records.items():
            with Path(record["oof_predictions"]).open() as handle:
                predictions[mode] = {int(r["graph_id"]): r for r in csv.DictReader(handle)}
        assert predictions["ordered"].keys() == predictions["unordered"].keys()
        for gid, reference in predictions["ordered"].items():
            candidate = predictions["unordered"][gid]
            assert (reference["fold"], reference["true_label"]) == (candidate["fold"], candidate["true_label"])
        for fold in sorted({int(r["fold"]) for r in predictions["ordered"].values()}):
            row = {"dataset": dataset, "seed": manifest["seed"], "fold": fold}
            for mode in records:
                subset = [r for r in predictions[mode].values() if int(r["fold"]) == fold]
                row[mode] = float(np.mean([r["true_label"] == r["predicted_label"] for r in subset]))
            row["delta_pp"] = 100 * (row["unordered"] - row["ordered"])
            folds.append(row)
        row = {"dataset": dataset, "seed": manifest["seed"], "model": records["ordered"]["model"]}
        for mode, record in records.items():
            row[f"{mode}_acc"] = record["test_acc_mean"]
            row[f"{mode}_std"] = record["test_acc_std"]
            row[f"{mode}_seconds"] = manifest.get("timings", {}).get(f"{dataset}/{mode}", None)
            if augmented:
                diagnostics = json.loads(record["augmentation_diagnostics"])
                for short, metric in (("generated", "generated_count"), ("accepted", "selected_count"),
                                      ("wl_evaluated", "wl_evaluated_count"),
                                      ("pre_alignment_accepted", "pre_alignment_selected_count")):
                    row[f"{mode}_{short}"] = int(diagnostics.get(f"node_add_hard_negative_{metric}", 0))
                assert "node_addition_hard_negative" in configs[list(records).index(mode)]["negative_schemes"]
            if baseline_dir:
                previous = Path(baseline_dir) / mode / slug(dataset)
                prior_args = json.loads((previous / "run_args.json").read_text())
                assert prior_args["seed"] == manifest["seed"]
                prior, = json.loads((previous / "context_aware_gnn_rows.json").read_text())
                with Path(prior["oof_predictions"]).open() as handle:
                    prior_predictions = {int(r["graph_id"]): r for r in csv.DictReader(handle)}
                assert predictions[mode].keys() == prior_predictions.keys()
                for gid, p in predictions[mode].items():
                    assert (p["fold"], p["true_label"]) == (prior_predictions[gid]["fold"], prior_predictions[gid]["true_label"])
                row[f"{mode}_noaug_acc"] = prior["test_acc_mean"]
                row[f"{mode}_augmentation_delta_pp"] = 100 * (record["test_acc_mean"] - prior["test_acc_mean"])
        row["delta_pp"] = 100 * (row["unordered_acc"] - row["ordered_acc"])
        rows.append(row)
    write_csv(out / "comparison.csv", rows)
    write_csv(out / "paired_folds.csv", folds)
    lines = [
        "# Ordered / unordered 2-WL 对照实验", "",
        f"完成 {len(rows)}/{len(manifest['datasets'])} 个数据集；seed={manifest['seed']}，50 epochs，5-fold nested CV。",
        "使用 configs/ca_gnn_current.csv 和现有 contextual_infonce_lcb_sparse_consistent 语义负采样配置。",
        ("两组均加入 node-addition 生成式负增强：加边 20%，4 候选，损失权重 0.05，标签偏置 0.8，informativeness >= 0.05；GNN similarity >= 0.8，joint WL dissimilarity >= 0.5；验证梯度余弦 >= -0.10（encoder）。"
         if augmented else "本轮不加入生成式图增强。"),
        "两组重跑，只有 wl2_pair_mode 不同（输出目录除外）；逐图核对 test fold 和标签完全相同。验证集选择 epoch。",
        "unordered 保留对角 pair，每个 {u,v} 只计一次；初始端点标签和每个替换消息均无序化。每轮 pair 总数从 n² 变为 n(n+1)/2。",
        "", "| 数据集 | 模型 | Ordered accuracy | Unordered accuracy | Δ (pp) |",
        "|---|---|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['model']} | {100*r['ordered_acc']:.2f} ± {100*r['ordered_std']:.2f}% | {100*r['unordered_acc']:.2f} ± {100*r['unordered_std']:.2f}% | {r['delta_pp']:+.2f} |")
    if rows:
        delta = np.mean([r["delta_pp"] for r in rows])
        wins = sum(r["delta_pp"] > 1e-10 for r in rows)
        losses = sum(r["delta_pp"] < -1e-10 for r in rows)
        lines += ["", f"已完成数据集的宏平均变化：{delta:+.2f} pp；unordered {wins} 胜 / {losses} 负 / {len(rows)-wins-losses} 平。",
                  "单种子结果只用于此次消融比较；表中 ± 是五折标准差，不能据此认定多种子显著提升。"]
    if augmented:
        lines += ["", "生成候选的 joint-WL 筛选也使用对应 ordered/unordered 2-WL，深度为 (1-WL=3, 2-WL=1)。每 anchor 仅联合评估 1/4 个候选；每 batch anchor 上限 ENZYMES/IMDB-BINARY=8、PROTEINS=4、NCI1=1，其余不限。未评估候选不能被接受。",
                  "", "| 数据集 | Ordered 生成 / 最终接受 | Unordered 生成 / 最终接受 |",
                  "|---|---:|---:|"]
        for r in rows:
            lines.append(f"| {r['dataset']} | {r['ordered_generated']} / {r['ordered_accepted']} | {r['unordered_generated']} / {r['unordered_accepted']} |")
        lines += ["", "生成或接受数为零的条件不会实际施加生成式负损失；class scalers 随 2-WL 核变化，故两种 pair 模式的有效增强类别可能不同。"]
    if baseline_dir:
        lines += ["", "与上一轮无生成式增强结果的对照（相同种子、逐图同折）：", "",
                  "| 数据集 | Ordered 无增强 → 有增强 | Δ pp | Unordered 无增强 → 有增强 | Δ pp |",
                  "|---|---:|---:|---:|---:|"]
        for r in rows:
            lines.append(f"| {r['dataset']} | {100*r['ordered_noaug_acc']:.2f}% → {100*r['ordered_acc']:.2f}% | {r['ordered_augmentation_delta_pp']:+.2f} | {100*r['unordered_noaug_acc']:.2f}% → {100*r['unordered_acc']:.2f}% | {r['unordered_augmentation_delta_pp']:+.2f} |")
    lines += ["", "完整命令、源码校验和、环境版本与耗时见 manifest.json；逐折对照见 paired_folds.csv。"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--cuda-devices", nargs="+", default=[str(i) for i in range(7)])
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results/wl2_pair_ablation_20260930")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--generative-negative-augmentation", action="store_true",
                        help="Add the existing 20%-edge node-addition/validation-gradient profile to both arms.")
    parser.add_argument("--baseline-run-dir", type=Path, default=None)
    args = parser.parse_args()
    out = args.run_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if args.summarize_only:
        print(json.dumps(summarize(out, json.loads(manifest_path.read_text())), indent=2))
        return
    if manifest_path.exists():
        raise RuntimeError("Run directory already initialized; use a new directory or --summarize-only")
    snapshot = out / "snapshot"
    snapshot.mkdir()
    files = ["scripts/train_gin_gine_wl_node_labels.py", "scripts/run_wl2_pair_ablation.py",
             "scripts/node_addition_hard_negatives.py", "tests/test_wl2_pair_modes.py",
             "tests/test_node_addition_hard_negatives.py",
             "context_aware_wl/run_context_aware_gnn_search.py", "context_aware_wl/run_context_aware_small3.py",
             "configs/ca_gnn_current.csv", "configs/semantic_lcb_sparse_consistent.json"]
    checksums = {}
    for name in files:
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
        checksums[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    import torch
    import torch_geometric
    manifest = {"datasets": args.datasets, "seed": args.seed, "source_sha256": checksums,
                "generative_negative_augmentation": args.generative_negative_augmentation,
                "baseline_run_dir": str(args.baseline_run_dir.resolve()) if args.baseline_run_dir else None,
                "python": sys.version, "torch": torch.__version__, "torch_geometric": torch_geometric.__version__,
                "commands": {}, "timings": {}, "failures": []}
    tasks = []
    for index, dataset in enumerate(args.datasets):
        for mode in ("ordered", "unordered"):
            command = [sys.executable, str(ROOT / "context_aware_wl/run_context_aware_gnn_search.py"),
                       "--datasets", dataset, "--models", "auto", "--use-best-gnn-configs",
                       "--best-gnn-config-csv", str(snapshot / "configs/ca_gnn_current.csv"),
                       "--negative-schemes", "contextual_infonce_lcb_sparse_consistent",
                       "--per-dataset-negative-config", str(snapshot / "configs/semantic_lcb_sparse_consistent.json"),
                       "--epochs", "50", "--cv-folds", "5", "--cv-protocol", "nested", "--seed", str(args.seed),
                       "--wl2-mode", "exact", "--wl2-pair-mode", mode,
                       "--runs-dir", str(out / mode), "--run-name", slug(dataset)]
            if args.generative_negative_augmentation:
                position = command.index("contextual_infonce_lcb_sparse_consistent") + 1
                command.insert(position, "node_addition_hard_negative")
                command.extend([
                    "--node-add-edge-ratio", "0.20", "--node-add-candidates", "4",
                    "--node-add-hard-negative-weight", "0.05", "--node-add-class-label-bias", "0.8",
                    "--node-add-informative-threshold", "0.05", "--node-add-wl-iterations", "3",
                    "--node-add-wl2-iterations", "1", "--node-add-max-wl-candidates-per-anchor", "1",
                    "--node-add-max-wl-anchors-per-batch", str(NODE_ADD_ANCHOR_CAPS.get(dataset, 0)),
                    "--node-add-min-embedding-similarity", "0.8", "--node-add-min-wl-dissimilarity", "0.5",
                    "--node-add-negative-margin", "0.2", "--node-add-temperature", "0.1",
                    "--node-add-validation-gradient-alignment", "--node-add-validation-gradient-threshold", "-0.10",
                    "--node-add-validation-gradient-scope", "encoder", "--save-learning-curves",
                ])
            gpu = args.cuda_devices[index % len(args.cuda_devices)]
            manifest["commands"][f"{dataset}/{mode}"] = {"argv": command, "CUDA_VISIBLE_DEVICES": gpu,
                                                        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
            tasks.append((dataset, mode, gpu, command))
    manifest_path.write_text(json.dumps(manifest, indent=2))
    (out / "logs").mkdir()
    def run(task):
        dataset, mode, gpu, command = task
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
        started = time.monotonic()
        print(f"START {dataset}/{mode} gpu={gpu}", flush=True)
        with (out / "logs" / f"{slug(dataset)}_{mode}.log").open("w") as log:
            proc = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        return dataset, mode, proc.returncode, time.monotonic() - started
    with ThreadPoolExecutor(max_workers=2 * len(args.cuda_devices)) as pool:
        for future in as_completed([pool.submit(run, task) for task in tasks]):
            dataset, mode, code, elapsed = future.result()
            key = f"{dataset}/{mode}"
            manifest["timings"][key] = elapsed
            if code:
                manifest["failures"].append({"task": key, "returncode": code})
            manifest_path.write_text(json.dumps(manifest, indent=2))
            print(f"DONE {key} rc={code} seconds={elapsed:.1f}", flush=True)
            summarize(out, manifest)
    rows = summarize(out, manifest)
    if manifest["failures"] or len(rows) != len(args.datasets):
        raise RuntimeError(f"Incomplete experiment: {manifest['failures']}")
    print(f"Complete: {out / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
