#!/usr/bin/env python3
"""Run structural/high-order fallback benchmarks on the same 7 TU datasets."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import queue
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_dense_adj, to_dense_batch

from run_gnn_benchmarks import (
    BenchmarkRecord,
    label_distribution,
    preprocess_data_list,
    resolve_pooling,
    safe_name,
    seed_everything,
    select_indices,
    stratified_kfold,
)
from run_gnn_benchmarks import MessagePassingClassifier


DEFAULT_DATASETS = ["MUTAG", "PTC_MR", "ENZYMES", "IMDB-BINARY", "BZR", "COX2", "DHFR"]
DEFAULT_MODELS = ["ppgn", "gsn", "dgk_svm"]


class PPGNLayer(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.left = nn.Linear(hidden_dim, hidden_dim)
        self.right = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        left = self.left(h)
        right = self.right(h)
        mult = torch.einsum("bikc,bkjc->bijc", left, right) / math.sqrt(max(1, h.size(1)))
        out = self.out(torch.cat([h, mult], dim=-1))
        out = self.norm(out + h)
        return F.relu(out) * pair_mask.unsqueeze(-1)


class PPGNStyleClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.node_proj = nn.Linear(in_dim, hidden_dim)
        self.pair_in = nn.Linear(hidden_dim + 2, hidden_dim)
        self.layers = nn.ModuleList(PPGNLayer(hidden_dim) for _ in range(num_layers))
        self.dropout = dropout
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, batch) -> torch.Tensor:
        x_dense, node_mask = to_dense_batch(batch.x, batch.batch)
        adj = to_dense_adj(batch.edge_index, batch=batch.batch, max_num_nodes=x_dense.size(1)).clamp(max=1.0)
        eye = torch.eye(x_dense.size(1), device=x_dense.device, dtype=x_dense.dtype).unsqueeze(0).expand_as(adj)
        z = F.relu(self.node_proj(x_dense))
        pair = z.unsqueeze(2) + z.unsqueeze(1)
        pair_mask = node_mask.unsqueeze(1) & node_mask.unsqueeze(2)
        h = F.relu(self.pair_in(torch.cat([adj.unsqueeze(-1), eye.unsqueeze(-1), pair], dim=-1)))
        h = h * pair_mask.unsqueeze(-1)
        for layer in self.layers:
            h = layer(h, pair_mask)
            h = F.dropout(h, p=self.dropout, training=self.training)
        denom = pair_mask.sum(dim=(1, 2)).clamp_min(1).unsqueeze(-1)
        mean_pool = h.sum(dim=(1, 2)) / denom
        max_pool = h.masked_fill(~pair_mask.unsqueeze(-1), -1e9).amax(dim=(1, 2))
        max_pool = torch.where(torch.isfinite(max_pool), max_pool, torch.zeros_like(max_pool))
        return self.classifier(torch.cat([mean_pool, max_pool], dim=-1))


def graph_from_data(data) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(range(int(data.num_nodes)))
    edge_index = data.edge_index.detach().cpu().numpy()
    for u, v in edge_index.T.tolist():
        if int(u) != int(v):
            graph.add_edge(int(u), int(v))
    return graph


def structural_node_features(data) -> torch.Tensor:
    graph = graph_from_data(data)
    degrees = dict(graph.degree())
    triangles = nx.triangles(graph)
    clustering = nx.clustering(graph)
    two_hop = {}
    for node in graph.nodes:
        seen = set()
        for nbr in graph.neighbors(node):
            seen.update(graph.neighbors(nbr))
        seen.discard(node)
        seen.difference_update(graph.neighbors(node))
        two_hop[node] = len(seen)
    rows = []
    for node in range(int(data.num_nodes)):
        rows.append(
            [
                math.log1p(degrees.get(node, 0)),
                math.log1p(triangles.get(node, 0)),
                clustering.get(node, 0.0),
                math.log1p(two_hop.get(node, 0)),
            ]
        )
    return torch.tensor(rows, dtype=torch.float)


def add_gsn_features(data_list: list) -> tuple[list, int]:
    struct_dim = 4
    augmented = []
    struct_blocks = []
    for data in data_list:
        data = data.clone()
        struct = structural_node_features(data)
        struct_blocks.append(struct)
        data.x = torch.cat([data.x.float(), struct], dim=-1)
        augmented.append(data)
    all_struct = torch.cat(struct_blocks, dim=0)
    mean = all_struct.mean(dim=0)
    std = all_struct.std(dim=0).clamp_min(1e-6)
    for data in augmented:
        data.x[:, -struct_dim:] = (data.x[:, -struct_dim:] - mean) / std
    return augmented, int(augmented[0].x.size(-1))


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            y = batch.y.view(-1).long()
            loss = F.cross_entropy(logits, y, reduction="sum")
            total_loss += float(loss.detach().cpu())
            correct += int((logits.argmax(dim=-1) == y).sum().detach().cpu())
            total += int(y.numel())
    return (correct / total if total else 0.0, total_loss / total if total else 0.0)


def train_neural(
    dataset_name: str,
    model_name: str,
    dataset: TUDataset,
    data_list: list,
    labels: np.ndarray,
    in_dim: int,
    args: argparse.Namespace,
    device: torch.device,
) -> BenchmarkRecord:
    if model_name == "gsn":
        data_list, in_dim = add_gsn_features(data_list)
    splits = stratified_kfold(labels, args.cv_folds, seed=args.seed, protocol=args.cv_protocol)
    split_tests: list[float] = []
    split_vals: list[float] = []
    best_epochs: list[int] = []
    start = time.time()

    for fold, (train_idx, val_idx, test_idx) in enumerate(splits):
        seed_everything(args.seed + fold)
        train_loader = DataLoader([data_list[i] for i in train_idx], batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader([data_list[i] for i in val_idx], batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader([data_list[i] for i in test_idx], batch_size=args.batch_size, shuffle=False)

        if model_name == "ppgn":
            model = PPGNStyleClassifier(
                in_dim=in_dim,
                hidden_dim=args.hidden_dim,
                num_layers=args.num_layers,
                num_classes=int(dataset.num_classes),
                dropout=args.dropout,
            ).to(device)
        elif model_name == "gsn":
            model = MessagePassingClassifier(
                model_name="gin",
                in_dim=in_dim,
                hidden_dim=args.hidden_dim,
                num_layers=args.num_layers,
                num_classes=int(dataset.num_classes),
                dropout=args.dropout,
                pooling=resolve_pooling(dataset_name, args.pooling),
                pna_deg=None,
                gat_heads=4,
            ).to(device)
        else:
            raise ValueError(model_name)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_decay_step, gamma=args.lr_decay_gamma)
        best_val = -1.0
        best_test = 0.0
        best_epoch = 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                loss = F.cross_entropy(model(batch), batch.y.view(-1).long())
                loss.backward()
                optimizer.step()
            val_acc, _ = evaluate(model, val_loader, device)
            test_acc, _ = evaluate(model, test_loader, device)
            if val_acc >= best_val:
                best_val = val_acc
                best_test = test_acc
                best_epoch = epoch
            scheduler.step()
        split_vals.append(best_val)
        split_tests.append(best_test)
        best_epochs.append(best_epoch)
        print(f"{dataset_name}/{model_name} fold {fold + 1}: val={best_val:.4f} test={best_test:.4f}", flush=True)

    return BenchmarkRecord(
        dataset=dataset_name,
        model=model_name,
        implementation=implementation_name(model_name),
        total_graphs=len(dataset),
        selected_graphs=len(data_list),
        class_distribution=label_distribution(labels),
        max_nodes_selected=max(int(data.num_nodes) for data in data_list),
        node_features=in_dim,
        cv_folds=args.cv_folds,
        cv_protocol=args.cv_protocol,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        pooling=resolve_pooling(dataset_name, args.pooling),
        feature_policy=args.feature_policy,
        lr=args.lr,
        weight_decay=args.weight_decay,
        test_acc_mean=float(np.mean(split_tests)),
        test_acc_std=float(np.std(split_tests)),
        val_acc_mean=float(np.mean(split_vals)),
        val_acc_std=float(np.std(split_vals)),
        fold_best_epochs=json.dumps(best_epochs),
        fold_tests=json.dumps([float(value) for value in split_tests]),
        train_seconds=time.time() - start,
    )


def initial_node_labels(data) -> list[str]:
    x = data.x.detach().cpu()
    if x.numel() == 0:
        deg = torch.bincount(data.edge_index[0], minlength=int(data.num_nodes)).tolist()
        return [f"d{int(v)}" for v in deg]
    if x.size(1) <= 128:
        return [f"x{int(row.argmax().item())}" for row in x]
    return [f"x{hash(tuple((row > 0).nonzero().view(-1).tolist()))}" for row in x]


def dgk_feature_dict(data, wl_iters: int) -> dict[str, float]:
    graph = graph_from_data(data)
    feats: Counter[str] = Counter()
    labels = initial_node_labels(data)
    adj = [sorted(graph.neighbors(node)) for node in range(int(data.num_nodes))]
    for iteration in range(wl_iters + 1):
        feats.update(f"wl{iteration}:{label}" for label in labels)
        if iteration == wl_iters:
            break
        labels = [
            labels[node] + "|" + "|".join(sorted(labels[nbr] for nbr in adj[node]))
            for node in range(int(data.num_nodes))
        ]
    degs = [degree for _, degree in graph.degree()]
    feats["graph:nodes"] = graph.number_of_nodes()
    feats["graph:edges"] = graph.number_of_edges()
    feats["graph:triangles"] = sum(nx.triangles(graph).values()) / 3.0
    feats["graph:avg_degree"] = float(np.mean(degs)) if degs else 0.0
    for degree in degs:
        feats[f"degree:{min(int(degree), 20)}"] += 1.0
    return dict(feats)


def train_dgk_svm(dataset_name: str, dataset: TUDataset, data_list: list, labels: np.ndarray, in_dim: int, args: argparse.Namespace) -> BenchmarkRecord:
    start = time.time()
    feature_dicts = [dgk_feature_dict(data, args.wl_iters) for data in data_list]
    vectorizer = DictVectorizer(sparse=True)
    x_all = vectorizer.fit_transform(feature_dicts)
    splits = stratified_kfold(labels, args.cv_folds, seed=args.seed, protocol=args.cv_protocol)
    split_tests = []
    split_vals = []
    best_epochs = []
    for fold, (train_idx, val_idx, test_idx) in enumerate(splits):
        y_train = labels[train_idx]
        min_class = min(Counter(y_train.tolist()).values())
        inner_cv = max(2, min(3, min_class))
        clf = make_pipeline(
            StandardScaler(with_mean=False),
            GridSearchCV(
                SVC(kernel="rbf"),
                {"C": [0.1, 1.0, 10.0, 100.0], "gamma": ["scale", "auto"]},
                cv=StratifiedKFold(n_splits=inner_cv, shuffle=True, random_state=args.seed + fold),
                n_jobs=max(1, args.svm_jobs),
                scoring="accuracy",
            ),
        )
        clf.fit(x_all[train_idx], y_train)
        val_acc = accuracy_score(labels[val_idx], clf.predict(x_all[val_idx]))
        test_acc = accuracy_score(labels[test_idx], clf.predict(x_all[test_idx]))
        split_vals.append(float(val_acc))
        split_tests.append(float(test_acc))
        best_epochs.append(0)
        print(f"{dataset_name}/dgk_svm fold {fold + 1}: val={val_acc:.4f} test={test_acc:.4f}", flush=True)

    return BenchmarkRecord(
        dataset=dataset_name,
        model="dgk_svm",
        implementation=implementation_name("dgk_svm"),
        total_graphs=len(dataset),
        selected_graphs=len(data_list),
        class_distribution=label_distribution(labels),
        max_nodes_selected=max(int(data.num_nodes) for data in data_list),
        node_features=in_dim,
        cv_folds=args.cv_folds,
        cv_protocol=args.cv_protocol,
        epochs=0,
        batch_size=0,
        hidden_dim=0,
        num_layers=0,
        dropout=0.0,
        pooling="kernel",
        feature_policy=args.feature_policy,
        lr=0.0,
        weight_decay=0.0,
        test_acc_mean=float(np.mean(split_tests)),
        test_acc_std=float(np.std(split_tests)),
        val_acc_mean=float(np.mean(split_vals)),
        val_acc_std=float(np.std(split_vals)),
        fold_best_epochs=json.dumps(best_epochs),
        fold_tests=json.dumps([float(value) for value in split_tests]),
        train_seconds=time.time() - start,
    )


def implementation_name(model_name: str) -> str:
    mapping = {
        "ppgn": "Local PPGN-style invariant pair-tensor network; official PPGN code was not available as a TU CLI",
        "gsn": "Local GSN-style GIN augmented with degree/triangle/clustering/two-hop structural counts; official GSN requires graph-tool",
        "dgk_svm": "Local DGK-style WL/rooted-subgraph feature dictionary with RBF SVM; official DGK clone has no runnable TU benchmark CLI",
    }
    return mapping[model_name]


def load_dataset_record(dataset_name: str, model_name: str, args: argparse.Namespace, device: torch.device) -> BenchmarkRecord:
    dataset = TUDataset(root=str(args.data_root), name=dataset_name)
    labels_all = np.array([int(dataset[i].y.item()) for i in range(len(dataset))], dtype=int)
    sizes = np.array([int(dataset[i].num_nodes) for i in range(len(dataset))], dtype=int)
    selected, _ = select_indices(labels_all, sizes, max_graphs=args.max_graphs, max_nodes=args.max_nodes, seed=args.seed)
    labels = labels_all[selected]
    data_list, in_dim = preprocess_data_list(
        dataset,
        selected,
        dataset_name=dataset_name,
        feature_policy=args.feature_policy,
        degree_cap=args.degree_cap,
    )
    if model_name == "dgk_svm":
        return train_dgk_svm(dataset_name, dataset, data_list, labels, in_dim, args)
    return train_neural(dataset_name, model_name, dataset, data_list, labels, in_dim, args, device)


def write_outputs(records: list[BenchmarkRecord], failures: list[dict], out_dir: Path, args: argparse.Namespace) -> None:
    rows = [asdict(row) for row in records]
    (out_dir / "summary.partial.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with (out_dir / "summary.partial.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    if failures:
        (out_dir / "failures.partial.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    lines = [
        "# Structural Fallback Benchmarks",
        "",
        f"- Datasets: {', '.join(args.datasets)}",
        f"- Models: {', '.join(args.models)}",
        f"- CV: {args.cv_folds}-fold {args.cv_protocol}",
        "",
        "| Dataset | Model | Test acc | Val acc | Implementation |",
        "|---|---|---:|---:|---|",
    ]
    for rec in sorted(records, key=lambda item: (item.dataset, item.model)):
        lines.append(
            f"| {rec.dataset} | {rec.model} | {rec.test_acc_mean:.4f} +/- {rec.test_acc_std:.4f} | "
            f"{rec.val_acc_mean:.4f} +/- {rec.val_acc_std:.4f} | {rec.implementation} |"
        )
    if failures:
        lines.extend(["", "## Failures", ""])
        for failure in failures:
            lines.append(f"- {failure['dataset']}/{failure['model']}: rc={failure.get('returncode')}, log `{failure['log']}`")
    (out_dir / "STRUCTURAL_BENCHMARKS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def worker_command(args: argparse.Namespace, dataset: str, model: str, workers_root: Path) -> list[str]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--datasets",
        dataset,
        "--models",
        model,
        "--data-root",
        str(args.data_root),
        "--results-dir",
        str(workers_root),
        "--run-name",
        f"{safe_name(dataset)}_{model}",
        "--seed",
        str(args.seed),
        "--cv-folds",
        str(args.cv_folds),
        "--cv-protocol",
        args.cv_protocol,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--hidden-dim",
        str(args.hidden_dim),
        "--num-layers",
        str(args.num_layers),
        "--dropout",
        str(args.dropout),
        "--pooling",
        args.pooling,
        "--feature-policy",
        args.feature_policy,
        "--degree-cap",
        str(args.degree_cap),
        "--lr",
        str(args.lr),
        "--lr-decay-step",
        str(args.lr_decay_step),
        "--lr-decay-gamma",
        str(args.lr_decay_gamma),
        "--weight-decay",
        str(args.weight_decay),
        "--wl-iters",
        str(args.wl_iters),
        "--svm-jobs",
        str(args.svm_jobs),
    ]
    return cmd


def run_sequential(args: argparse.Namespace) -> list[BenchmarkRecord]:
    out_dir = args.results_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    records = []
    failures = []
    for dataset in args.datasets:
        for model in args.models:
            try:
                records.append(load_dataset_record(dataset, model, args, device))
                write_outputs(records, failures, out_dir, args)
            except Exception as exc:
                failures.append({"dataset": dataset, "model": model, "message": str(exc), "log": ""})
                write_outputs(records, failures, out_dir, args)
                print(f"{dataset}/{model}: failed: {exc}", flush=True)
    if not records:
        raise RuntimeError(f"no records; failures={failures}")
    return records


def run_parallel(args: argparse.Namespace) -> list[BenchmarkRecord]:
    out_dir = args.results_dir / args.run_name
    workers_root = out_dir / "workers"
    logs_dir = out_dir / "logs"
    workers_root.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(dataset, model) for dataset in args.datasets for model in args.models]
    slots: queue.Queue[str] = queue.Queue()
    devices = args.cuda_devices if args.cuda_devices else [""]
    for idx in range(max(1, args.jobs)):
        slots.put(devices[idx % len(devices)])

    def run_task(dataset: str, model: str) -> tuple[str, str, int, Path]:
        cuda_id = slots.get()
        try:
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = str(args.omp_threads)
            env["MKL_NUM_THREADS"] = str(args.omp_threads)
            if model == "dgk_svm" or args.no_cuda:
                env["CUDA_VISIBLE_DEVICES"] = ""
            elif cuda_id:
                env["CUDA_VISIBLE_DEVICES"] = str(cuda_id)
            log_path = logs_dir / f"{safe_name(dataset)}_{model}.log"
            with log_path.open("w", encoding="utf-8") as fh:
                proc = subprocess.run(worker_command(args, dataset, model, workers_root), cwd=Path(__file__).resolve().parents[1], env=env, stdout=fh, stderr=subprocess.STDOUT, check=False)
            return dataset, model, int(proc.returncode), log_path
        finally:
            slots.put(cuda_id)

    failures = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(run_task, dataset, model) for dataset, model in tasks]
        for future in as_completed(futures):
            dataset, model, code, log_path = future.result()
            print(f"{dataset}/{model}: {'ok' if code == 0 else 'failed'}; log={log_path}", flush=True)
            if code != 0:
                failures.append({"dataset": dataset, "model": model, "returncode": code, "log": str(log_path)})
            records = collect_worker_records(tasks, workers_root)
            write_outputs(records, failures, out_dir, args)
    records = collect_worker_records(tasks, workers_root)
    if not records:
        raise RuntimeError(f"no records; failures={failures}")
    write_outputs(records, failures, out_dir, args)
    (out_dir / "summary.json").write_text(json.dumps([asdict(row) for row in records], indent=2), encoding="utf-8")
    if failures:
        (out_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    return records


def collect_worker_records(tasks: list[tuple[str, str]], workers_root: Path) -> list[BenchmarkRecord]:
    records = []
    for dataset, model in tasks:
        path = workers_root / f"{safe_name(dataset)}_{model}" / "summary.partial.json"
        if not path.exists():
            path = workers_root / f"{safe_name(dataset)}_{model}" / "summary.json"
        if not path.exists():
            continue
        for row in json.loads(path.read_text(encoding="utf-8")):
            records.append(BenchmarkRecord(**row))
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=DEFAULT_DATASETS)
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    parser.add_argument("--data-root", type=Path, default=Path("data/TUDataset"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/benchmarks"))
    parser.add_argument("--run-name", default="")
    parser.add_argument("--max-graphs", type=int, default=None)
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-protocol", choices=["nested", "paper"], default="nested")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--pooling", choices=["auto", "add", "mean"], default="auto")
    parser.add_argument("--feature-policy", choices=["auto", "gin-paper", "degree", "constant", "provided"], default="gin-paper")
    parser.add_argument("--degree-cap", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr-decay-step", type=int, default=50)
    parser.add_argument("--lr-decay-gamma", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--wl-iters", type=int, default=3)
    parser.add_argument("--svm-jobs", type=int, default=2)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cuda-devices", nargs="*", default=[])
    parser.add_argument("--omp-threads", type=int, default=4)
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if not args.run_name:
        args.run_name = "structural_benchmarks_" + time.strftime("%Y%m%d_%H%M%S")
    args.models = [model.lower() for model in args.models]
    unknown = sorted(set(args.models) - set(DEFAULT_MODELS))
    if unknown:
        raise ValueError(f"unknown models: {unknown}; available={DEFAULT_MODELS}")
    return args


def main() -> None:
    args = parse_args()
    records = run_sequential(args) if args.worker or args.jobs <= 1 else run_parallel(args)
    out_dir = args.results_dir / args.run_name
    (out_dir / "summary.json").write_text(json.dumps([asdict(row) for row in records], indent=2), encoding="utf-8")
    print(f"wrote {len(records)} structural record(s) to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
