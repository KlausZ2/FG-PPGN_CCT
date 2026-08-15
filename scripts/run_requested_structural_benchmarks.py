#!/usr/bin/env python3
"""Run requested structural benchmarks with the local same-protocol harness."""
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

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_add_pool, global_mean_pool
from torch_geometric.utils import to_dense_adj, to_dense_batch


DEFAULT_DATASETS = ["MUTAG", "PTC_MR", "ENZYMES", "IMDB-BINARY", "BZR", "COX2", "DHFR"]
DEFAULT_MODELS = ["dgk_svm", "gsn_struct", "ppgn"]
SOCIAL_DATASETS = {"COLLAB", "IMDB-BINARY", "IMDB-MULTI", "REDDIT-BINARY", "REDDIT-MULTI-5K"}
DEGREE_FEATURE_DATASETS = {"COLLAB", "IMDB-BINARY", "IMDB-MULTI"}


@dataclass
class StructuralRecord:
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
    notes: str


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


def stratified_kfold(labels: np.ndarray, folds: int, *, seed: int, protocol: str) -> list[tuple[list[int], list[int], list[int]]]:
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[np.ndarray]] = {}
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        rng.shuffle(idx)
        by_class[int(label)] = [part.astype(int) for part in np.array_split(idx, folds)]

    splits: list[tuple[list[int], list[int], list[int]]] = []
    for fold in range(folds):
        val_fold = fold if protocol == "paper" else (fold + 1) % folds
        train_parts = []
        for parts in by_class.values():
            if protocol == "paper":
                keep = [part for idx, part in enumerate(parts) if idx != fold]
            else:
                keep = [part for idx, part in enumerate(parts) if idx not in {fold, val_fold}]
            train_parts.append(np.concatenate(keep))
        test = np.concatenate([parts[fold] for parts in by_class.values()]).astype(int).tolist()
        val = np.concatenate([parts[val_fold] for parts in by_class.values()]).astype(int).tolist()
        train = np.concatenate(train_parts).astype(int).tolist()
        rng.shuffle(train)
        rng.shuffle(val)
        rng.shuffle(test)
        splits.append((train, val, test))
    return splits


def degree_one_hot(data, degree_cap: int) -> torch.Tensor:
    deg = torch.bincount(data.edge_index[0], minlength=int(data.num_nodes)).long()
    deg = torch.clamp(deg, max=degree_cap)
    return F.one_hot(deg, num_classes=degree_cap + 1).float()


def preprocess_data_list(dataset: TUDataset, selected: np.ndarray, *, dataset_name: str, feature_policy: str, degree_cap: int) -> tuple[list, int]:
    if feature_policy == "auto":
        feature_policy = "gin-paper"
    out = []
    for local_id, global_id in enumerate(selected):
        data = dataset[int(global_id)].clone()
        if data.x is None:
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
        out.append(data)
    return out, int(out[0].x.size(-1))


def make_mlp(in_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, out_dim), nn.BatchNorm1d(out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim))


class GSNStructGIN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int, num_classes: int, dropout: float, pooling: str) -> None:
        super().__init__()
        self.dropout = dropout
        self.pooling = pooling
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for idx in range(num_layers):
            layer_in = in_dim if idx == 0 else hidden_dim
            self.convs.append(GINConv(make_mlp(layer_in, hidden_dim)))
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
            x = F.relu(norm(conv(x, batch.edge_index)))
            x = F.dropout(x, p=self.dropout, training=self.training)
        if self.pooling == "mean":
            h = global_mean_pool(x, batch.batch)
        else:
            h = global_add_pool(x, batch.batch)
        return self.classifier(h)


class PPGNLayer(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(hidden_dim * 2 + 2, hidden_dim, kernel_size=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
        )

    def forward(self, z: torch.Tensor, adj: torch.Tensor, eye: torch.Tensor, mask2: torch.Tensor) -> torch.Tensor:
        n = max(1, z.size(-1))
        prod = torch.matmul(z, z) / math.sqrt(n)
        inp = torch.cat([z, prod, adj.unsqueeze(1), eye.unsqueeze(1)], dim=1)
        return self.net(inp) * mask2.unsqueeze(1)


class PPGNClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.dropout = dropout
        self.node_in = nn.Linear(in_dim, hidden_dim)
        self.edge_in = nn.Linear(2, hidden_dim)
        self.layers = nn.ModuleList([PPGNLayer(hidden_dim) for _ in range(num_layers)])
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, batch) -> torch.Tensor:
        dense_x, mask = to_dense_batch(batch.x, batch.batch)
        adj = to_dense_adj(batch.edge_index, batch.batch, max_num_nodes=dense_x.size(1)).float()
        bsz, num_nodes, _ = dense_x.shape
        eye = torch.eye(num_nodes, device=dense_x.device).unsqueeze(0).expand(bsz, -1, -1)
        mask2 = mask.unsqueeze(1) & mask.unsqueeze(2)

        node_h = self.node_in(dense_x)
        pair_h = node_h.unsqueeze(2) + node_h.unsqueeze(1)
        edge_h = self.edge_in(torch.stack([adj, eye], dim=-1))
        z = (pair_h + edge_h).permute(0, 3, 1, 2) * mask2.unsqueeze(1)
        for layer in self.layers:
            z = layer(z, adj, eye, mask2)
            z = F.dropout(z, p=self.dropout, training=self.training)

        denom = mask2.float().sum(dim=(1, 2)).clamp_min(1.0).unsqueeze(-1)
        mean_pool = (z.permute(0, 2, 3, 1) * mask2.unsqueeze(-1)).sum(dim=(1, 2)) / denom
        max_pool = z.masked_fill(~mask2.unsqueeze(1), -1e9).amax(dim=(2, 3))
        max_pool = torch.where(max_pool < -1e8, torch.zeros_like(max_pool), max_pool)
        return self.classifier(torch.cat([mean_pool, max_pool], dim=-1))


def pyg_to_nx(data) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(range(int(data.num_nodes)))
    edges = data.edge_index.detach().cpu().t().numpy().tolist()
    graph.add_edges_from((int(a), int(b)) for a, b in edges if int(a) != int(b))
    return graph


def structural_node_features(data) -> torch.Tensor:
    graph = pyg_to_nx(data)
    n = int(data.num_nodes)
    degrees = np.array([graph.degree(i) for i in range(n)], dtype=np.float32)
    triangles_dict = nx.triangles(graph)
    triangles = np.array([triangles_dict.get(i, 0) for i in range(n)], dtype=np.float32)
    clustering_dict = nx.clustering(graph)
    clustering = np.array([clustering_dict.get(i, 0.0) for i in range(n)], dtype=np.float32)
    try:
        core_dict = nx.core_number(graph)
        core = np.array([core_dict.get(i, 0) for i in range(n)], dtype=np.float32)
    except nx.NetworkXError:
        core = np.zeros(n, dtype=np.float32)
    feat = np.stack(
        [
            degrees,
            np.log1p(degrees),
            triangles,
            np.log1p(triangles),
            clustering,
            core,
        ],
        axis=1,
    )
    scale = np.maximum(feat.max(axis=0, keepdims=True), 1.0)
    return torch.from_numpy(feat / scale).float()


def with_gsn_struct_features(data_list: list) -> list:
    out = []
    for data in data_list:
        cloned = data.clone()
        cloned.x = torch.cat([cloned.x.float(), structural_node_features(cloned)], dim=-1)
        out.append(cloned)
    return out


def initial_node_label(data, node: int) -> str:
    x = data.x[node].detach().cpu()
    if x.numel() <= 128:
        if torch.all((x == 0) | (x == 1)) and float(x.sum()) == 1.0:
            return f"x{int(torch.argmax(x).item())}"
        rounded = tuple(float(f"{v:.3g}") for v in x.tolist())
        return "x" + repr(rounded)
    return f"deg{int(data.edge_index[0].eq(node).sum().item())}"


def dgk_feature_dict(data, wl_iters: int, degree_cap: int) -> dict[str, float]:
    graph = pyg_to_nx(data)
    features: dict[str, float] = {}
    labels = {node: initial_node_label(data, node) for node in graph.nodes}
    for label in labels.values():
        features[f"wl0:{label}"] = features.get(f"wl0:{label}", 0.0) + 1.0

    for h in range(1, wl_iters + 1):
        new_labels = {}
        for node in graph.nodes:
            neigh = sorted(labels[nbr] for nbr in graph.neighbors(node))
            new_labels[node] = labels[node] + "|" + ",".join(neigh)
        label_map = {label: idx for idx, label in enumerate(sorted(set(new_labels.values())))}
        labels = {node: str(label_map[label]) for node, label in new_labels.items()}
        for label in labels.values():
            features[f"wl{h}:{label}"] = features.get(f"wl{h}:{label}", 0.0) + 1.0

    degrees = [min(int(graph.degree(node)), degree_cap) for node in graph.nodes]
    for deg in degrees:
        features[f"deg:{deg}"] = features.get(f"deg:{deg}", 0.0) + 1.0
    triangles = sum(nx.triangles(graph).values()) / 3.0 if graph.number_of_nodes() else 0.0
    features["stat:nodes"] = float(graph.number_of_nodes())
    features["stat:edges"] = float(graph.number_of_edges())
    features["stat:triangles"] = float(triangles)
    features["stat:avg_clustering"] = float(nx.average_clustering(graph)) if graph.number_of_nodes() else 0.0
    return features


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total = 0
    correct = 0
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        y = batch.y.view(-1).long()
        loss = F.cross_entropy(logits, y, reduction="sum")
        total_loss += float(loss.detach().cpu())
        pred = logits.argmax(dim=-1)
        correct += int((pred == y).sum().detach().cpu())
        total += int(y.numel())
    return (correct / total, total_loss / total) if total else (0.0, 0.0)


def train_neural_model(dataset_name: str, model_name: str, dataset: TUDataset, data_list: list, labels: np.ndarray, in_dim: int, args: argparse.Namespace, device: torch.device) -> StructuralRecord:
    if model_name == "gsn_struct":
        data_list = with_gsn_struct_features(data_list)
        in_dim = int(data_list[0].x.size(-1))

    splits = stratified_kfold(labels, args.cv_folds, seed=args.seed, protocol=args.cv_protocol)
    tests: list[float] = []
    vals: list[float] = []
    best_epochs: list[int] = []
    start = time.time()
    batch_size = min(args.batch_size, args.ppgn_batch_size) if model_name == "ppgn" else args.batch_size

    for fold, (train_idx, val_idx, test_idx) in enumerate(splits):
        seed_everything(args.seed + fold)
        train_loader = DataLoader([data_list[i] for i in train_idx], batch_size=batch_size, shuffle=True)
        val_loader = DataLoader([data_list[i] for i in val_idx], batch_size=batch_size, shuffle=False)
        test_loader = DataLoader([data_list[i] for i in test_idx], batch_size=batch_size, shuffle=False)

        if model_name == "ppgn":
            model = PPGNClassifier(
                in_dim=in_dim,
                hidden_dim=args.hidden_dim,
                num_layers=args.num_layers,
                num_classes=int(dataset.num_classes),
                dropout=args.dropout,
            ).to(device)
        else:
            pooling = "mean" if dataset_name in SOCIAL_DATASETS else "add"
            model = GSNStructGIN(
                in_dim=in_dim,
                hidden_dim=args.hidden_dim,
                num_layers=args.num_layers,
                num_classes=int(dataset.num_classes),
                dropout=args.dropout,
                pooling=pooling,
            ).to(device)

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
        vals.append(best_val)
        tests.append(best_test)
        best_epochs.append(best_epoch)
        print(f"{dataset_name}/{model_name} fold {fold + 1}: val={best_val:.4f}, test={best_test:.4f}, epoch={best_epoch}", flush=True)

    elapsed = time.time() - start
    return make_record(
        dataset_name,
        model_name,
        implementation_name(model_name),
        dataset,
        data_list,
        labels,
        in_dim,
        args,
        batch_size,
        tests,
        vals,
        best_epochs,
        elapsed,
        notes="local same-protocol neural implementation",
    )


def train_dgk_svm(dataset_name: str, dataset: TUDataset, data_list: list, labels: np.ndarray, in_dim: int, args: argparse.Namespace) -> StructuralRecord:
    start = time.time()
    features = [dgk_feature_dict(data, args.dgk_wl_iters, args.degree_cap) for data in data_list]
    splits = stratified_kfold(labels, args.cv_folds, seed=args.seed, protocol=args.cv_protocol)
    tests: list[float] = []
    vals: list[float] = []
    best_params: list[int] = []
    vectorizer = DictVectorizer(sparse=True)
    x_all = vectorizer.fit_transform(features)

    for fold, (train_idx, val_idx, test_idx) in enumerate(splits):
        scaler = StandardScaler(with_mean=False)
        x_train = scaler.fit_transform(x_all[train_idx])
        x_val = scaler.transform(x_all[val_idx])
        x_test = scaler.transform(x_all[test_idx])
        y_train = labels[train_idx]
        y_val = labels[val_idx]
        y_test = labels[test_idx]

        best_val = -1.0
        best_test = 0.0
        best_c_idx = 0
        for c_idx, c in enumerate(args.svm_c):
            for gamma in args.svm_gamma:
                clf = SVC(C=float(c), gamma=gamma, kernel=args.svm_kernel, cache_size=2048)
                clf.fit(x_train, y_train)
                val_acc = accuracy_score(y_val, clf.predict(x_val))
                test_acc = accuracy_score(y_test, clf.predict(x_test))
                if val_acc >= best_val:
                    best_val = float(val_acc)
                    best_test = float(test_acc)
                    best_c_idx = c_idx
        vals.append(best_val)
        tests.append(best_test)
        best_params.append(best_c_idx)
        print(f"{dataset_name}/dgk_svm fold {fold + 1}: val={best_val:.4f}, test={best_test:.4f}", flush=True)

    elapsed = time.time() - start
    return make_record(
        dataset_name,
        "dgk_svm",
        implementation_name("dgk_svm"),
        dataset,
        data_list,
        labels,
        in_dim,
        args,
        args.batch_size,
        tests,
        vals,
        best_params,
        elapsed,
        notes=f"WL-token/graphlet DGK-style features + SVM; feature_vocab={len(vectorizer.vocabulary_)}",
    )


def implementation_name(model_name: str) -> str:
    mapping = {
        "dgk_svm": "local DGK-style WL/graphlet feature extractor plus sklearn SVM; official DGK repo cloned at external/benchmarks/Deep-Graph-Kernels",
        "gsn_struct": "local GSN-style GIN with node-level substructure count features; official GSN repo requires graph-tool",
        "ppgn": "local dense PPGN-style pairwise invariant network",
    }
    return mapping[model_name]


def make_record(
    dataset_name: str,
    model_name: str,
    implementation: str,
    dataset: TUDataset,
    data_list: list,
    labels: np.ndarray,
    in_dim: int,
    args: argparse.Namespace,
    batch_size: int,
    tests: list[float],
    vals: list[float],
    best_epochs: list[int],
    elapsed: float,
    *,
    notes: str,
) -> StructuralRecord:
    return StructuralRecord(
        dataset=dataset_name,
        model=model_name,
        implementation=implementation,
        total_graphs=len(dataset),
        selected_graphs=len(data_list),
        class_distribution=label_distribution(labels),
        max_nodes_selected=max(int(data.num_nodes) for data in data_list),
        node_features=in_dim,
        cv_folds=args.cv_folds,
        cv_protocol=args.cv_protocol,
        epochs=args.epochs if model_name != "dgk_svm" else 0,
        batch_size=batch_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        feature_policy=args.feature_policy,
        lr=args.lr,
        weight_decay=args.weight_decay,
        test_acc_mean=float(np.mean(tests)),
        test_acc_std=float(np.std(tests)),
        val_acc_mean=float(np.mean(vals)),
        val_acc_std=float(np.std(vals)),
        fold_best_epochs=json.dumps(best_epochs),
        fold_tests=json.dumps([float(v) for v in tests]),
        train_seconds=elapsed,
        notes=notes,
    )


def run_one(dataset_name: str, model_name: str, args: argparse.Namespace, device: torch.device) -> StructuralRecord:
    dataset = TUDataset(root=str(args.data_root), name=dataset_name)
    labels = np.array([int(dataset[i].y.item()) for i in range(len(dataset))], dtype=int)
    selected = np.arange(len(dataset), dtype=int)
    data_list, in_dim = preprocess_data_list(
        dataset,
        selected,
        dataset_name=dataset_name,
        feature_policy=args.feature_policy,
        degree_cap=args.degree_cap,
    )
    if model_name == "dgk_svm":
        return train_dgk_svm(dataset_name, dataset, data_list, labels, in_dim, args)
    return train_neural_model(dataset_name, model_name, dataset, data_list, labels, in_dim, args, device)


def write_outputs(records: list[StructuralRecord], failures: list[dict], out_dir: Path, args: argparse.Namespace) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [asdict(rec) for rec in records]
    (out_dir / "summary.partial.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with (out_dir / "summary.partial.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    if failures:
        (out_dir / "failures.partial.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")

    lines = [
        "# Requested Structural Benchmarks",
        "",
        f"- Datasets: {', '.join(args.datasets)}",
        f"- Models: {', '.join(args.models)}",
        f"- CV: {args.cv_folds}-fold {args.cv_protocol}",
        f"- Epochs: {args.epochs} for neural models; DGK+SVM uses nested C/gamma selection.",
        "",
        "| Dataset | Model | Test acc | Val acc | Notes |",
        "|---|---|---:|---:|---|",
    ]
    for rec in sorted(records, key=lambda item: (item.dataset, item.model)):
        lines.append(
            f"| {rec.dataset} | {rec.model} | {rec.test_acc_mean:.4f} +/- {rec.test_acc_std:.4f} | "
            f"{rec.val_acc_mean:.4f} +/- {rec.val_acc_std:.4f} | {rec.notes} |"
        )
    if failures:
        lines.extend(["", "## Failures", ""])
        for failure in failures:
            lines.append(f"- {failure['dataset']}/{failure['model']}: rc={failure.get('returncode')}, log `{failure.get('log')}`")
    (out_dir / "REQUESTED_STRUCTURAL_BENCHMARKS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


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
        "--ppgn-batch-size",
        str(args.ppgn_batch_size),
        "--hidden-dim",
        str(args.hidden_dim),
        "--num-layers",
        str(args.num_layers),
        "--dropout",
        str(args.dropout),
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
        "--dgk-wl-iters",
        str(args.dgk_wl_iters),
        "--svm-kernel",
        args.svm_kernel,
        "--svm-c",
        *[str(v) for v in args.svm_c],
        "--svm-gamma",
        *args.svm_gamma,
    ]
    if args.no_cuda:
        cmd.append("--no-cuda")
    return cmd


def run_sequential(args: argparse.Namespace) -> list[StructuralRecord]:
    out_dir = args.results_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    records: list[StructuralRecord] = []
    failures: list[dict] = []
    for dataset in args.datasets:
        for model in args.models:
            try:
                rec = run_one(dataset, model, args, device)
                records.append(rec)
                write_outputs(records, failures, out_dir, args)
            except Exception as exc:
                failures.append({"dataset": dataset, "model": model, "message": str(exc)})
                print(f"{dataset}/{model}: FAILED {exc}", flush=True)
                write_outputs(records, failures, out_dir, args)
    if not records:
        raise RuntimeError(f"no successful structural records; failures={failures}")
    write_outputs(records, failures, out_dir, args)
    return records


def run_parallel(args: argparse.Namespace) -> list[StructuralRecord]:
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

    def worker(dataset: str, model: str) -> tuple[str, str, int, Path]:
        cuda_id = slots.get()
        try:
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = str(args.omp_threads)
            env["MKL_NUM_THREADS"] = str(args.omp_threads)
            if model == "dgk_svm" or args.no_cuda:
                env["CUDA_VISIBLE_DEVICES"] = ""
            elif cuda_id:
                env["CUDA_VISIBLE_DEVICES"] = cuda_id
            log_path = logs_dir / f"{safe_name(dataset)}_{model}.log"
            cmd = worker_command(args, dataset, model, workers_root)
            with log_path.open("w", encoding="utf-8") as fh:
                proc = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], env=env, stdout=fh, stderr=subprocess.STDOUT, check=False)
            return dataset, model, int(proc.returncode), log_path
        finally:
            slots.put(cuda_id)

    failures: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(worker, dataset, model) for dataset, model in tasks]
        for future in as_completed(futures):
            dataset, model, code, log_path = future.result()
            print(f"{dataset}/{model}: {'ok' if code == 0 else f'failed rc={code}'}; log={log_path}", flush=True)
            if code != 0:
                failures.append({"dataset": dataset, "model": model, "returncode": code, "log": str(log_path)})

    records: list[StructuralRecord] = []
    for dataset, model in tasks:
        summary_path = workers_root / f"{safe_name(dataset)}_{model}" / "summary.partial.json"
        if not summary_path.exists():
            continue
        for row in json.loads(summary_path.read_text(encoding="utf-8")):
            records.append(StructuralRecord(**row))
    if failures:
        (out_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    if not records:
        raise RuntimeError(f"no successful structural workers; failures={failures}")
    write_outputs(records, failures, out_dir, args)
    (out_dir / "summary.json").write_text(json.dumps([asdict(row) for row in records], indent=2), encoding="utf-8")
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=DEFAULT_DATASETS)
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    parser.add_argument("--data-root", type=Path, default=Path("data/TUDataset"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/benchmarks"))
    parser.add_argument("--run-name", default="")
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-protocol", choices=["nested", "paper"], default="nested")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--ppgn-batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--feature-policy", choices=["auto", "gin-paper", "degree", "constant", "provided"], default="gin-paper")
    parser.add_argument("--degree-cap", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr-decay-step", type=int, default=50)
    parser.add_argument("--lr-decay-gamma", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--dgk-wl-iters", type=int, default=3)
    parser.add_argument("--svm-kernel", default="rbf")
    parser.add_argument("--svm-c", nargs="*", type=float, default=[0.1, 1.0, 10.0, 100.0])
    parser.add_argument("--svm-gamma", nargs="*", default=["scale", "auto"])
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--cuda-devices", nargs="*", default=["1", "0"])
    parser.add_argument("--omp-threads", type=int, default=4)
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if not args.run_name:
        args.run_name = "requested_structural_models_" + time.strftime("%Y%m%d_%H%M%S")
    args.models = [model.lower() for model in args.models]
    unknown = sorted(set(args.models) - set(DEFAULT_MODELS))
    if unknown:
        raise ValueError(f"unknown structural models: {unknown}; available={DEFAULT_MODELS}")
    return args


def main() -> None:
    args = parse_args()
    if args.worker or args.jobs <= 1:
        records = run_sequential(args)
    else:
        records = run_parallel(args)
    print(f"wrote {len(records)} structural record(s) to {args.results_dir / args.run_name}", flush=True)


if __name__ == "__main__":
    main()
