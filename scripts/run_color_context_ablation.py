#!/usr/bin/env python3
"""Remove same-graph color context, paired with an existing generative run.

Executes a frozen source snapshot. The reference run supplies every training
argument; only context_weight and artifact paths change. No tuning is done.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import difflib
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["NCI1", "PROTEINS", "MUTAG", "PTC_MR", "ENZYMES", "IMDB-BINARY", "COX2"]
RUNNER = "context_aware_wl/run_context_aware_gnn_search.py"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    # Training writes some JSON files in place; retry a transient partial write.
    for attempt in range(20):
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            if attempt == 19:
                raise
            time.sleep(0.05)


def slug(name):
    return name.lower().replace("-", "_")


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def summarize(out, manifest):
    rows, folds, audit = [], [], {}
    baseline = Path(manifest["baseline_run_dir"])
    mode = manifest["wl2_pair_mode"]
    overrides_path = out / "baseline_overrides.json"
    overrides = read_json(overrides_path) if overrides_path.exists() else {}
    for dataset in manifest["datasets"]:
        folders = {"context": Path(overrides.get(dataset, baseline / mode / slug(dataset))), "no_context": out / "no_context" / slug(dataset)}
        if any(not (p / "context_aware_gnn_rows.json").exists() for p in folders.values()):
            continue
        records, configs, predictions = {}, {}, {}
        for condition, folder in folders.items():
            records[condition], = read_json(folder / "context_aware_gnn_rows.json")
            configs[condition] = read_json(folder / "run_args.json")
            with Path(records[condition]["oof_predictions"]).open() as handle:
                predictions[condition] = {int(r["graph_id"]): r for r in csv.DictReader(handle)}
        a, b = configs["context"], configs["no_context"]
        differing = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
        allowed = {"context_weight", "runs_dir", "best_gnn_config_csv", "per_dataset_negative_config"}
        assert differing <= allowed, (dataset, differing)
        for key in ("best_gnn_config_csv", "per_dataset_negative_config"):
            assert sha(Path(a[key])) == sha(Path(b[key])), (dataset, key)
        assert b["context_weight"] == 0.0 and a.get("context_weight") is None
        assert a["seed"] == b["seed"] == manifest["seed"]
        assert a["epochs"] == b["epochs"] == 50
        assert a["cv_folds"] == b["cv_folds"] == 5
        assert a["cv_protocol"] == b["cv_protocol"] == "nested"
        assert "node_addition_hard_negative" in b["negative_schemes"]
        assert b["node_add_validation_gradient_alignment"]
        assert predictions["context"].keys() == predictions["no_context"].keys()
        for gid, p in predictions["context"].items():
            q = predictions["no_context"][gid]
            assert (p["fold"], p["true_label"]) == (q["fold"], q["true_label"]), (dataset, gid)
        infos = {}
        for condition, folder in folders.items():
            paths = list((folder / slug(dataset)).glob("*_context_info.json"))
            assert len(paths) == 1, paths
            infos[condition] = json.loads(paths[0].read_text())
        kernel_checks = {}
        for order in ("1", "2"):
            old, new = infos["context"][order], infos["no_context"][order]
            assert old["context_weight"] == 0.5 and new["context_weight"] == 0.0
            for key in ("variant", "dim", "alpha", "base_mode", "scalar_weight", "use_idf", "count_power", "old_soft_blend", "scale", "num_colors"):
                assert old[key] == new[key], (dataset, order, key)
            kernel_checks[order] = {"old_context_weight": old["context_weight"], "new_context_weight": new["context_weight"], "scalar_weight": new["scalar_weight"]}
        row = {"dataset": dataset, "seed": manifest["seed"], "model": records["context"]["model"]}
        for condition, record in records.items():
            row[condition + "_acc"] = record["test_acc_mean"]
            row[condition + "_std"] = record["test_acc_std"]
            diag = json.loads(record["augmentation_diagnostics"])
            for short, key in (("generated", "generated_count"), ("accepted", "selected_count")):
                row[condition + "_" + short] = int(diag.get("node_add_hard_negative_" + key, 0))
        row["delta_pp"] = 100 * (row["no_context_acc"] - row["context_acc"])
        for fold in sorted({int(p["fold"]) for p in predictions["context"].values()}):
            fr = {"dataset": dataset, "seed": manifest["seed"], "fold": fold}
            for condition in predictions:
                subset = [p for p in predictions[condition].values() if int(p["fold"]) == fold]
                fr[condition + "_acc"] = float(np.mean([p["true_label"] == p["predicted_label"] for p in subset]))
            fr["delta_pp"] = 100 * (fr["no_context_acc"] - fr["context_acc"])
            folds.append(fr)
        rows.append(row)
        audit[dataset] = {"paired_graphs": len(predictions["context"]), "different_args": sorted(differing), "kernels": kernel_checks}
    write_csv(out / "comparison.csv", rows)
    write_csv(out / "paired_folds.csv", folds)
    (out / "audit.json").write_text(json.dumps(audit, indent=2))
    lines = ["# 去除同图 color context 叠加：生成式负采样最优配置消融", "",
             f"完成 {len(rows)}/{len(manifest['datasets'])} 个配对数据集；seed={manifest['seed']}，50 epochs，5-fold nested CV，2-WL={mode}。",
             "仅将 lambda_ctx 从 0.5 改为 0；保留 scalar_weight=0.1、color embedding 训练、pooling、kernel 融合、GNN 及全部负采样参数。",
             "两组均保留语义负采样，以及新增节点生成式负采样：加边 20%，4 候选，joint-WL/GNN strict gate，encoder 验证梯度阈值 -0.10。",
             "基线复用同配置生成式实验；已核对核心源码校验和、配置内容、逐图 test fold 和标签。各条件分别用验证集选择 epoch。",
             "", "| 数据集 | 模型 | 有 context | 无 context | Δ pp |", "|---|---|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['model']} | {100*r['context_acc']:.2f} ± {100*r['context_std']:.2f}% | {100*r['no_context_acc']:.2f} ± {100*r['no_context_std']:.2f}% | {r['delta_pp']:+.2f} |")
    if rows:
        lines.extend(["", f"已完成数据集宏平均：有 context {100*np.mean([r['context_acc'] for r in rows]):.2f}%；无 context {100*np.mean([r['no_context_acc'] for r in rows]):.2f}%；差值 {np.mean([r['delta_pp'] for r in rows]):+.2f} pp。",
                      "", "| 数据集 | 有 context 生成 / 接受 | 无 context 生成 / 接受 |", "|---|---:|---:|"])
        for r in rows:
            lines.append(f"| {r['dataset']} | {r['context_generated']} / {r['context_accepted']} | {r['no_context_generated']} / {r['no_context_accepted']} |")
    lines.extend(["", "class scalers 随相似度重新计算，因此实际负样本生成/接受数量可以变化；这属于移除 context 的下游效果。零候选或零接受的条件没有实际生成式负损失。",
                  "单种子消融；± 为五折标准差。最优超参数来自现有配置，本轮没有重新搜索；结果不能单独证明多种子显著差异。",
                  "", "源码快照、完整命令、运行状态见 manifest.json；参数和配对核查见 audit.json；逐折结果见 paired_folds.csv。"])
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run-dir", type=Path, required=True)
    parser.add_argument("--baseline-overrides", type=Path, help="JSON mapping datasets to supplemental completed control directories.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--wl2-pair-mode", choices=["ordered", "unordered"], default="ordered")
    parser.add_argument("--cuda-devices", nargs="+", default=["6", "7"])
    parser.add_argument("--jobs-per-gpu", type=int, default=4)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--watch", action="store_true", help="Refresh paired results until both experiment arms finish.")
    args = parser.parse_args()
    out = args.run_dir.resolve()
    baseline = args.baseline_run_dir.resolve()
    if args.summarize_only or args.watch:
        while True:
            manifest = read_json(out / "manifest.json")
            rows = summarize(out, manifest)
            reference = read_json(baseline / "manifest.json")
            overrides_path = out / "baseline_overrides.json"
            overrides = read_json(overrides_path) if overrides_path.exists() else {}
            relevant_failures = [f for f in reference["failures"]
                                 if f["task"].endswith("/" + manifest["wl2_pair_mode"])
                                 and f["task"].split("/")[0] in manifest["datasets"]
                                 and f["task"].split("/")[0] not in overrides]
            if manifest["failures"] or relevant_failures:
                raise RuntimeError({"ablation": manifest["failures"], "reference": relevant_failures})
            print(f"Paired results: {len(rows)}/{len(manifest['datasets'])}", flush=True)
            if not args.watch:
                print(json.dumps(rows, indent=2))
                return
            if len(rows) == len(manifest["datasets"]) and manifest["status"] != "running":
                subprocess.run(
                    [sys.executable, str(ROOT / "scripts/audit_color_context_ablation.py"), "--run-dir", str(out)],
                    check=True,
                )
                report = ROOT / "context_aware_wl/COLOR_CONTEXT_ABLATION_GENERATIVE_REPORT.md"
                report.write_text((out / "REPORT.md").read_text() + f"\n结果目录：`{out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}`。\n")
                manifest["status"] = "complete"
                (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
                print(f"Complete: {out / 'REPORT.md'}", flush=True)
                return
            time.sleep(60)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise RuntimeError("Use a new output directory; --summarize-only reads existing runs.")
    if args.baseline_overrides:
        shutil.copy2(args.baseline_overrides, out / "baseline_overrides.json")
    reference = json.loads((baseline / "manifest.json").read_text())
    assert reference["generative_negative_augmentation"]
    for name, expected in reference["source_sha256"].items():
        if name != RUNNER:
            assert sha(ROOT / name) == expected, ("Baseline source changed", name)
    files = set(reference["source_sha256"]) | {RUNNER, "scripts/run_color_context_ablation.py", "scripts/disagreement_augmentation.py", "scripts/run_recent_gnn_datasets.py"}
    snapshot = out / "snapshot"
    checksums = {}
    for name in sorted(files):
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
        checksums[name] = sha(target)
    diff = "".join(difflib.unified_diff((baseline / "snapshot" / RUNNER).read_text().splitlines(True), (snapshot / RUNNER).read_text().splitlines(True), fromfile="baseline_runner", tofile="ablation_runner"))
    (out / "runner_change.patch").write_text(diff)
    manifest = {"datasets": args.datasets, "seed": reference["seed"], "wl2_pair_mode": args.wl2_pair_mode,
                "baseline_run_dir": str(baseline), "source_sha256": checksums, "commands": {}, "timings": {}, "failures": [], "status": "running"}
    tasks = []
    for dataset in args.datasets:
        command = list(reference["commands"][f"{dataset}/{args.wl2_pair_mode}"]["argv"])
        command[0:2] = [sys.executable, str(snapshot / RUNNER)]
        for flag, value in (("--runs-dir", out / "no_context"), ("--best-gnn-config-csv", snapshot / "configs/ca_gnn_current.csv"), ("--per-dataset-negative-config", snapshot / "configs/semantic_lcb_sparse_consistent.json")):
            command[command.index(flag) + 1] = str(value)
        command.extend(["--context-weight", "0", "--data-root", str(ROOT / "data/TUDataset"), "--svm-runs-dir", str(ROOT / "context_aware_wl/runs")])
        manifest["commands"][dataset] = {"argv": command}
        tasks.append((dataset, command))
    def save():
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    save()
    (out / "logs").mkdir()
    slots = queue.Queue()
    for _ in range(args.jobs_per_gpu):
        for gpu in args.cuda_devices:
            slots.put(gpu)
    def run(task):
        dataset, command = task
        gpu = slots.get()
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
        started = time.monotonic()
        print(f"START {dataset} gpu={gpu}", flush=True)
        try:
            with (out / "logs" / (slug(dataset) + ".log")).open("w") as log:
                process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            result_path = out / "no_context" / slug(dataset) / "context_aware_gnn_rows.json"
            code = process.returncode or (0 if result_path.exists() else 1)
            return dataset, gpu, code, time.monotonic() - started
        finally:
            slots.put(gpu)
    with ThreadPoolExecutor(max_workers=slots.qsize()) as pool:
        for future in as_completed([pool.submit(run, task) for task in tasks]):
            dataset, gpu, code, elapsed = future.result()
            manifest["commands"][dataset]["CUDA_VISIBLE_DEVICES"] = gpu
            manifest["timings"][dataset] = elapsed
            if code:
                manifest["failures"].append({"dataset": dataset, "returncode": code})
            save()
            print(f"DONE {dataset} rc={code} seconds={elapsed:.1f}", flush=True)
            summarize(out, manifest)
    rows = summarize(out, manifest)
    manifest["status"] = "failed" if manifest["failures"] else ("complete" if len(rows) == len(args.datasets) else "waiting_for_baseline")
    save()
    if manifest["failures"]:
        raise RuntimeError(manifest["failures"])
    print(f"{manifest['status']}: {out / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
