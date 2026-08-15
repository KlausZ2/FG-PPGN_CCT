#!/usr/bin/env python3
"""Run same-protocol GNN baselines on TUDataset graph classification tasks."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import queue
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import (
    GATConv,
    GCNConv,
    GINConv,
    GraphConv,
    PNAConv,
    SAGEConv,
    global_add_pool,
    global_mean_pool,
    global_sort_pool,
)
from torch_geometric.utils import degree


DEFAULT_DATASETS = [
    "MUTAG",
    "PTC_MR",
    "ENZYMES",
    "IMDB-BINARY",
    "BZR",
    "COX2",
    "DHFR",
    "PROTEINS",
    "NCI1",
    "COLLAB",
    "IMDB-MULTI",
]

DEFAULT_MODELS = ["gcn", "graphsage", "gat", "gin", "pna", "dgcnn"]
SOCIAL_DATASETS = {"COLLAB", "IMDB-BINARY", "IMDB-MULTI", "REDDIT-BINARY", "REDDIT-MULTI-5K"}
DEGREE_FEATURE_DATASETS = {"COLLAB", "IMDB-BINARY", "IMDB-MULTI"}
REDDIT_DATASETS = {"REDDIT-BINARY", "REDDIT-MULTI-5K", "REDDIT-MULTI-12K"}


@dataclass
class BenchmarkRecord:
    dataset: str
    model: str
    implementation: str
    total_graphs: int
    selected_graphs: int
    class_distribution: str
    max_nodes_selected: int
    node_features: int
    cv_folds: int
    cv_protocol: str
    epochs: int
    batch_size: int
    hidden_dim: int
    num_layers: int
    dropout: float
    pooling: str
    feature_policy: str
    lr: float
    weight_decay: float
    test_acc_mean: float
    test_acc_std: float
    val_acc_mean: float
    val_acc_std: float
    fold_best_epochs: str
    fold_tests: str
    train_seconds: float


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_name(name: str) -> str:
    return name.lower().replace("-", "_")


def label_distribution(labels: np.ndarray) -> str:
    unique, counts = np.unique(labels, return_counts=True)
    return ", ".join(f"{int(label)}:{int(count)}" for label, count in zip(unique, counts))


def stratified_kfold(
    labels: np.ndarray,
    folds: int,
    *,
    seed: int,
    protocol: str,
) -> list[tuple[list[int], list[int], list[int]]]:
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[np.ndarray]] = {}
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        rng.shuffle(idx)
        by_class[int(label)] = [part.astype(int) for part in np.array_split(idx, folds)]

    fold_splits: list[tuple[list[int], list[int], list[int]]] = []
    for fold in range(folds):
        val_fold = fold if protocol == "paper" else (fold + 1) % folds
        test_parts = [parts[fold] for parts in by_class.values()]
        val_parts = [parts[val_fold] for parts in by_class.values()]
        train_parts = []
        for parts in by_class.values():
            if protocol == "paper":
                keep = [part for idx, part in enumerate(parts) if idx != fold]
            else:
                keep = [part for idx, part in enumerate(parts) if idx not in {fold, val_fold}]
            train_parts.append(np.concatenate(keep))
        train = np.concatenate(train_parts).astype(int).tolist()
        val = np.concatenate(val_parts).astype(int).tolist()
        test = np.concatenate(test_parts).astype(int).tolist()
        rng.shuffle(train)
        rng.shuffle(val)
        rng.shuffle(test)
        fold_splits.append((train, val, test))
    return fold_splits


def select_indices(
    labels: np.ndarray,
    sizes: np.ndarray,
    *,
    max_graphs: int | None,
    max_nodes: int | None,
    seed: int,
) -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(seed)
    eligible = np.arange(len(labels), dtype=int)
    skipped_by_size = 0
    if max_nodes is not None:
        keep = sizes <= max_nodes
        skipped_by_size = int(np.sum(~keep))
        eligible = eligible[keep]

    if max_graphs is None or len(eligible) <= max_graphs:
        return np.array(sorted(eligible.tolist()), dtype=int), skipped_by_size

    selected: list[int] = []
    unique = np.unique(labels[eligible])
    per_class = max(1, max_graphs // max(1, len(unique)))
    for label in unique:
        candidates = eligible[labels[eligible] == label]
        take = min(per_class, len(candidates))
        if take > 0:
            selected.extend(rng.choice(candidates, size=take, replace=False).tolist())

    if len(selected) < max_graphs:
        chosen = set(selected)
        remaining = np.array([idx for idx in eligible if idx not in chosen], dtype=int)
        take = min(max_graphs - len(selected), len(remaining))
        if take > 0:
            selected.extend(rng.choice(remaining, size=take, replace=False).tolist())

    return np.array(sorted(selected), dtype=int), skipped_by_size


def degree_one_hot(data, degree_cap: int) -> torch.Tensor:
    deg = torch.bincount(data.edge_index[0], minlength=int(data.num_nodes)).long()
    deg = torch.clamp(deg, max=degree_cap)
    return F.one_hot(deg, num_classes=degree_cap + 1).float()


def preprocess_data_list(
    dataset: TUDataset,
    selected: np.ndarray,
    *,
    dataset_name: str,
    feature_policy: str,
    degree_cap: int,
) -> tuple[list, int]:
    data_list = []
    if feature_policy == "auto":
        feature_policy = "gin-paper"

    for local_id, global_id in enumerate(selected):
        data = dataset[int(global_id)].clone()
        if feature_policy == "gin-paper" and dataset_name in REDDIT_DATASETS:
            data.x = torch.ones((int(data.num_nodes), 1), dtype=torch.float)
        elif data.x is None:
            data.x = degree_one_hot(data, degree_cap)
        elif feature_policy == "degree" or (
            feature_policy == "gin-paper" and dataset_name in DEGREE_FEATURE_DATASETS and dataset.num_features == 0
        ):
            data.x = degree_one_hot(data, degree_cap)
        elif feature_policy == "constant":
            data.x = torch.ones((int(data.num_nodes), 1), dtype=torch.float)
        else:
            data.x = data.x.float()

        data.y = data.y.view(-1).long()
        data.graph_id = torch.tensor([int(global_id)], dtype=torch.long)
        data.local_id = torch.tensor([local_id], dtype=torch.long)
        data_list.append(data)

    return data_list, int(data_list[0].x.size(-1))


def make_mlp(in_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.BatchNorm1d(out_dim),
        nn.ReLU(),
        nn.Linear(out_dim, out_dim),
    )


class MessagePassingClassifier(nn.Module):
    def __init__(
        self,
        *,
        model_name: str,
        in_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_classes: int,
        dropout: float,
        pooling: str,
        pna_deg: torch.Tensor | None,
        gat_heads: int,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.dropout = dropout
        self.pooling = pooling
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for layer_idx in range(num_layers):
            layer_in = in_dim if layer_idx == 0 else hidden_dim
            if model_name == "gin":
                conv = GINConv(make_mlp(layer_in, hidden_dim))
            elif model_name == "gcn":
                conv = GCNConv(layer_in, hidden_dim)
            elif model_name == "graphsage":
                conv = SAGEConv(layer_in, hidden_dim)
            elif model_name == "gat":
                heads = max(1, int(gat_heads))
                if hidden_dim % heads != 0:
                    raise ValueError(f"hidden_dim={hidden_dim} must be divisible by gat_heads={heads}")
                conv = GATConv(layer_in, hidden_dim // heads, heads=heads, dropout=dropout, concat=True)
            elif model_name == "pna":
                if pna_deg is None:
                    raise ValueError("PNA requires a degree histogram")
                conv = PNAConv(
                    layer_in,
                    hidden_dim,
                    aggregators=["mean", "min", "max", "std"],
                    scalers=["identity", "amplification", "attenuation"],
                    deg=pna_deg,
                    towers=1,
                    pre_layers=1,
                    post_layers=1,
                    divide_input=False,
                )
            else:
                raise ValueError(f"unsupported message passing model: {model_name}")
            self.convs.append(conv)
            self.norms.append(nn.BatchNorm1d(hidden_dim))

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, batch) -> torch.Tensor:
        x = batch.x
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x, batch.edge_index)
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        if self.pooling == "mean":
            h = global_mean_pool(x, batch.batch)
        else:
            h = global_add_pool(x, batch.batch)
        return self.classifier(h)


class DGCNNStyleClassifier(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_classes: int,
        dropout: float,
        sortpool_k: int,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.sortpool_k = sortpool_k
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for layer_idx in range(num_layers):
            layer_in = in_dim if layer_idx == 0 else hidden_dim
            self.convs.append(GraphConv(layer_in, hidden_dim))
            self.norms.append(nn.BatchNorm1d(hidden_dim))

        pooled_dim = sortpool_k * hidden_dim * num_layers
        self.classifier = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, batch) -> torch.Tensor:
        x = batch.x
        layer_outputs = []
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x, batch.edge_index)
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            layer_outputs.append(x)
        x_all = torch.cat(layer_outputs, dim=-1)
        pooled = global_sort_pool(x_all, batch.batch, self.sortpool_k)
        return self.classifier(pooled)


def pna_degree_histogram(data_list: list, train_idx: list[int]) -> torch.Tensor:
    degrees = []
    for idx in train_idx:
        data = data_list[int(idx)]
        degrees.append(degree(data.edge_index[1], num_nodes=data.num_nodes, dtype=torch.long))
    if not degrees:
        return torch.ones(1, dtype=torch.long)
    all_degrees = torch.cat(degrees, dim=0)
    return torch.bincount(all_degrees, minlength=int(all_degrees.max().item()) + 1)


def resolve_pooling(dataset_name: str, pooling: str) -> str:
    if pooling == "auto":
        return "mean" if dataset_name in SOCIAL_DATASETS else "add"
    return pooling


def build_model(
    *,
    model_name: str,
    dataset_name: str,
    in_dim: int,
    num_classes: int,
    args: argparse.Namespace,
    pna_deg: torch.Tensor | None,
) -> nn.Module:
    pooling = resolve_pooling(dataset_name, args.pooling)
    if model_name == "dgcnn":
        return DGCNNStyleClassifier(
            in_dim=in_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_classes=num_classes,
            dropout=args.dropout,
            sortpool_k=args.sortpool_k,
        )
    return MessagePassingClassifier(
        model_name=model_name,
        in_dim=in_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_classes=num_classes,
        dropout=args.dropout,
        pooling=pooling,
        pna_deg=pna_deg,
        gat_heads=args.gat_heads,
    )


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        y = batch.y.view(-1).long()
        loss = F.cross_entropy(logits, y, reduction="sum")
        total_loss += float(loss.detach().cpu())
        pred = logits.argmax(dim=-1)
        correct += int((pred == y).sum().detach().cpu())
        total += int(y.numel())
    if total == 0:
        return 0.0, 0.0
    return correct / total, total_loss / total


def train_one(
    *,
    dataset_name: str,
    model_name: str,
    dataset: TUDataset,
    data_list: list,
    labels: np.ndarray,
    in_dim: int,
    args: argparse.Namespace,
    device: torch.device,
) -> BenchmarkRecord:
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

        pna_deg = pna_degree_histogram(data_list, train_idx) if model_name == "pna" else None
        model = build_model(
            model_name=model_name,
            dataset_name=dataset_name,
            in_dim=in_dim,
            num_classes=int(dataset.num_classes),
            args=args,
            pna_deg=pna_deg,
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.lr_decay_step,
            gamma=args.lr_decay_gamma,
        )

        best_val = -1.0
        best_test = 0.0
        best_epoch = 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                logits = model(batch)
                y = batch.y.view(-1).long()
                loss = F.cross_entropy(logits, y)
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
        print(
            f"{dataset_name}/{model_name} fold {fold + 1}/{args.cv_folds}: "
            f"best_val={best_val:.4f}, test_at_best_val={best_test:.4f}, epoch={best_epoch}",
            flush=True,
        )

    elapsed = time.time() - start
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
        train_seconds=elapsed,
    )


def implementation_name(model_name: str) -> str:
    mapping = {
        "gcn": "PyG GCNConv local same-protocol benchmark",
        "graphsage": "PyG SAGEConv local same-protocol benchmark",
        "gat": "PyG GATConv local same-protocol benchmark",
        "gin": "PyG GINConv local same-protocol benchmark; official GIN repo cloned in external/benchmarks/powerful-gnns",
        "pna": "PyG PNAConv local same-protocol benchmark; official PNA repo cloned in external/benchmarks/pna",
        "dgcnn": "PyG GraphConv plus global sort pooling DGCNN-style same-protocol benchmark; official DGCNN repo cloned in external/benchmarks/pytorch_DGCNN",
    }
    return mapping.get(model_name, model_name)


def write_records(records: list[BenchmarkRecord], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [asdict(record) for record in records]
    json_path = out_dir / "summary.json"
    csv_path = out_dir / "summary.csv"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def write_markdown(records: list[BenchmarkRecord], out_dir: Path, args: argparse.Namespace) -> None:
    path = out_dir / "BENCHMARK_COMPARISON.md"
    lines = [
        "# GNN Benchmark Comparison",
        "",
        f"- Datasets: {', '.join(args.datasets)}",
        f"- Models: {', '.join(args.models)}",
        f"- CV: {args.cv_folds}-fold {args.cv_protocol}",
        f"- Epochs: {args.epochs}",
        f"- Feature policy: {args.feature_policy}",
        f"- Hidden dim/layers/dropout: {args.hidden_dim}/{args.num_layers}/{args.dropout}",
        f"- Pooling: {args.pooling}",
        "",
        "| Dataset | Model | Test acc | Val acc | Best epochs |",
        "|---|---:|---:|---:|---|",
    ]
    for record in sorted(records, key=lambda item: (item.dataset, item.model)):
        lines.append(
            f"| {record.dataset} | {record.model} | "
            f"{record.test_acc_mean:.4f} +/- {record.test_acc_std:.4f} | "
            f"{record.val_acc_mean:.4f} +/- {record.val_acc_std:.4f} | "
            f"{record.fold_best_epochs} |"
        )
    lines.extend(
        [
            "",
            "## External Code",
            "",
            "- ESAN official code: `external/benchmarks/ESAN`.",
            "- GIN official code: `external/benchmarks/powerful-gnns`.",
            "- PNA official code: `external/benchmarks/pna`.",
            "- Benchmarking GNNs framework: `external/benchmarks/benchmarking-gnns`.",
            "- DGCNN official PyTorch code: `external/benchmarks/pytorch_DGCNN`.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_sequential(args: argparse.Namespace) -> list[BenchmarkRecord]:
    out_dir = args.results_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    print(f"Using device: {device}", flush=True)

    records: list[BenchmarkRecord] = []
    failures: list[dict[str, str]] = []
    for dataset_name in args.datasets:
        try:
            dataset = TUDataset(root=str(args.data_root), name=dataset_name)
            labels_all = np.array([int(dataset[i].y.item()) for i in range(len(dataset))], dtype=int)
            sizes = np.array([int(dataset[i].num_nodes) for i in range(len(dataset))], dtype=int)
            selected, skipped_by_size = select_indices(
                labels_all,
                sizes,
                max_graphs=args.max_graphs,
                max_nodes=args.max_nodes,
                seed=args.seed,
            )
            if len(selected) < 4 or len(np.unique(labels_all[selected])) < 2:
                raise RuntimeError(f"not enough selected graphs/classes; selected={len(selected)}")
            labels = labels_all[selected]
            data_list, in_dim = preprocess_data_list(
                dataset,
                selected,
                dataset_name=dataset_name,
                feature_policy=args.feature_policy,
                degree_cap=args.degree_cap,
            )
            print(
                f"{dataset_name}: selected {len(selected)}/{len(dataset)} graphs; "
                f"skipped_by_size={skipped_by_size}; labels {label_distribution(labels)}",
                flush=True,
            )
            for model_name in args.models:
                record = train_one(
                    dataset_name=dataset_name,
                    model_name=model_name,
                    dataset=dataset,
                    data_list=data_list,
                    labels=labels,
                    in_dim=in_dim,
                    args=args,
                    device=device,
                )
                records.append(record)
                write_records(records, out_dir)
                write_markdown(records, out_dir, args)
        except Exception as exc:
            failures.append({"dataset": dataset_name, "message": str(exc)})
            print(f"{dataset_name}: FAILED/SKIPPED: {exc}", flush=True)

    if failures:
        (out_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    if not records:
        raise RuntimeError(f"no successful benchmark runs; failures={failures}")
    write_records(records, out_dir)
    write_markdown(records, out_dir, args)
    return records


def worker_command(args: argparse.Namespace, dataset: str, model: str, out_root: Path) -> list[str]:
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
        str(out_root),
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
        "--gat-heads",
        str(args.gat_heads),
        "--sortpool-k",
        str(args.sortpool_k),
    ]
    if args.max_graphs is not None:
        cmd.extend(["--max-graphs", str(args.max_graphs)])
    if args.max_nodes is not None:
        cmd.extend(["--max-nodes", str(args.max_nodes)])
    if args.no_cuda:
        cmd.append("--no-cuda")
    return cmd


def run_parallel(args: argparse.Namespace) -> list[BenchmarkRecord]:
    out_dir = args.results_dir / args.run_name
    workers_root = out_dir / "workers"
    logs_dir = out_dir / "logs"
    workers_root.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(dataset, model) for dataset in args.datasets for model in args.models]
    cuda_devices = args.cuda_devices if args.cuda_devices else [""]
    slots: queue.Queue[str] = queue.Queue()
    for idx in range(max(1, args.jobs)):
        slots.put(cuda_devices[idx % len(cuda_devices)])

    def run_task(dataset: str, model: str) -> tuple[str, str, int, Path]:
        cuda_id = slots.get()
        try:
            env = os.environ.copy()
            if cuda_id:
                env["CUDA_VISIBLE_DEVICES"] = str(cuda_id)
            elif args.no_cuda:
                env["CUDA_VISIBLE_DEVICES"] = ""
            log_path = logs_dir / f"{safe_name(dataset)}_{model}.log"
            cmd = worker_command(args, dataset, model, workers_root)
            with log_path.open("w", encoding="utf-8") as log_fh:
                proc = subprocess.run(
                    cmd,
                    cwd=Path(__file__).resolve().parents[1],
                    env=env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            return dataset, model, int(proc.returncode), log_path
        finally:
            slots.put(cuda_id)

    failures = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(run_task, dataset, model) for dataset, model in tasks]
        for future in as_completed(futures):
            dataset, model, code, log_path = future.result()
            status = "ok" if code == 0 else f"failed rc={code}"
            print(f"{dataset}/{model}: {status}; log={log_path}", flush=True)
            if code != 0:
                failures.append({"dataset": dataset, "model": model, "returncode": code, "log": str(log_path)})

    records: list[BenchmarkRecord] = []
    for dataset, model in tasks:
        summary_path = workers_root / f"{safe_name(dataset)}_{model}" / "summary.json"
        if not summary_path.exists():
            continue
        rows = json.loads(summary_path.read_text(encoding="utf-8"))
        for row in rows:
            records.append(BenchmarkRecord(**row))

    if failures:
        (out_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    if not records:
        raise RuntimeError(f"no successful benchmark workers; failures={failures}")
    write_records(records, out_dir)
    write_markdown(records, out_dir, args)
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=DEFAULT_DATASETS)
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    parser.add_argument("--data-root", type=Path, default=Path("data/TUDataset"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/benchmarks"))
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--max-graphs", type=int, default=None)
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-protocol", choices=["nested", "paper"], default="nested")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--pooling", choices=["auto", "add", "mean"], default="auto")
    parser.add_argument("--feature-policy", choices=["auto", "gin-paper", "degree", "constant", "provided"], default="gin-paper")
    parser.add_argument("--degree-cap", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr-decay-step", type=int, default=50)
    parser.add_argument("--lr-decay-gamma", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--gat-heads", type=int, default=4)
    parser.add_argument("--sortpool-k", type=int, default=30)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cuda-devices", nargs="*", default=[])
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if not args.run_name:
        args.run_name = time.strftime("gnn_benchmarks_%Y%m%d_%H%M%S")
    args.models = [model.lower() for model in args.models]
    unknown = sorted(set(args.models) - set(DEFAULT_MODELS))
    if unknown:
        raise ValueError(f"unknown models: {unknown}; available={DEFAULT_MODELS}")
    if args.cv_folds < 2:
        raise ValueError("--cv-folds must be at least 2")
    return args


def main() -> None:
    args = parse_args()
    if args.worker or args.jobs <= 1:
        records = run_sequential(args)
    else:
        records = run_parallel(args)
    out_dir = args.results_dir / args.run_name
    print(f"wrote {len(records)} benchmark record(s) to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
