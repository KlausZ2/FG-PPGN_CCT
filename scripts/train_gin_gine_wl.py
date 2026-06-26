#!/usr/bin/env python3
"""Train GIN/GINE baselines and WL-guided contrastive variants.

The script uses PyTorch Geometric's GINConv/GINEConv implementations and the
existing WL utilities in ``run_recent_gnn_datasets.py``. It is intentionally
single-file so the experimental assumptions are easy to audit.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, GINConv, global_add_pool, global_mean_pool

from run_recent_gnn_datasets import (
    analyze_kernel,
    build_adj_list,
    kernel_from_features,
    wl1_features,
    wl2_features,
    wl3_features,
)


DATASETS = [
    "MUTAG",
    "PTC_MR",
    "PROTEINS",
    "NCI1",
    "COLLAB",
    "IMDB-BINARY",
    "IMDB-MULTI",
    "REDDIT-BINARY",
    "REDDIT-MULTI-5K",
]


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


def format_float(value: float, digits: int = 4) -> str:
    if value is None or not math.isfinite(float(value)):
        return "NA"
    return f"{float(value):.{digits}f}"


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
        if len(remaining) > 0:
            take = min(max_graphs - len(selected), len(remaining))
            selected.extend(rng.choice(remaining, size=take, replace=False).tolist())

    return np.array(sorted(selected), dtype=int), skipped_by_size


def stratified_split(
    labels: np.ndarray,
    *,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple[list[int], list[int], list[int]]:
    rng = np.random.default_rng(seed)
    train: list[int] = []
    val: list[int] = []
    test: list[int] = []
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        rng.shuffle(idx)
        n = len(idx)
        if n >= 3:
            n_test = max(1, int(round(n * (1.0 - train_ratio - val_ratio))))
            n_val = max(1, int(round(n * val_ratio)))
            if n_test + n_val >= n:
                n_test = 1
                n_val = 1
            n_train = n - n_val - n_test
        elif n == 2:
            n_train, n_val, n_test = 1, 0, 1
        else:
            n_train, n_val, n_test = 1, 0, 0
        train.extend(idx[:n_train].tolist())
        val.extend(idx[n_train : n_train + n_val].tolist())
        test.extend(idx[n_train + n_val : n_train + n_val + n_test].tolist())

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    if not val:
        val = test.copy()
    if not test:
        test = val.copy()
    return train, val, test


def stratified_kfold(
    labels: np.ndarray,
    folds: int,
    *,
    seed: int,
    protocol: str,
) -> list[tuple[list[int], list[int], list[int]]]:
    """Return train/val/test indices for stratified outer folds.

    The test fold is fold ``f`` and validation is fold ``f+1``. This keeps all
    graphs in test exactly once when ``folds`` divides each class approximately,
    while avoiding an extra nested CV dependency.
    """
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[np.ndarray]] = {}
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        rng.shuffle(idx)
        by_class[int(label)] = [part.astype(int) for part in np.array_split(idx, folds)]

    fold_splits: list[tuple[list[int], list[int], list[int]]] = []
    for fold in range(folds):
        if protocol == "paper":
            val_fold = fold
        else:
            val_fold = (fold + 1) % folds if folds > 2 else fold
        test_parts = [parts[fold] for parts in by_class.values()]
        val_parts = [parts[val_fold] for parts in by_class.values()]
        train_parts = [
            np.concatenate([part for idx, part in enumerate(parts) if idx not in {fold, val_fold}])
            if folds > 2 and protocol != "paper"
            else np.concatenate([part for idx, part in enumerate(parts) if idx != fold])
            for parts in by_class.values()
        ]
        train = np.concatenate(train_parts).astype(int).tolist()
        val = np.concatenate(val_parts).astype(int).tolist()
        test = np.concatenate(test_parts).astype(int).tolist()
        rng.shuffle(train)
        rng.shuffle(val)
        rng.shuffle(test)
        fold_splits.append((train, val, test))
    return fold_splits


def make_mlp(in_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.BatchNorm1d(out_dim),
        nn.ReLU(),
        nn.Linear(out_dim, out_dim),
    )


class GraphClassifier(nn.Module):
    def __init__(
        self,
        *,
        model_type: str,
        in_dim: int,
        edge_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_classes: int,
        dropout: float,
        pooling: str,
        projection_dim: int,
    ) -> None:
        super().__init__()
        self.model_type = model_type
        self.dropout = dropout
        self.pooling = pooling
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for layer_idx in range(num_layers):
            layer_in = in_dim if layer_idx == 0 else hidden_dim
            mlp = make_mlp(layer_in, hidden_dim)
            if model_type == "gin":
                conv = GINConv(mlp)
            elif model_type == "gine":
                conv = GINEConv(mlp, edge_dim=edge_dim)
            else:
                raise ValueError(f"unknown model type: {model_type}")
            self.convs.append(conv)
            self.norms.append(nn.BatchNorm1d(hidden_dim))

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, projection_dim),
        )

    def forward(self, batch):
        x = batch.x
        edge_attr = getattr(batch, "edge_attr", None)
        for conv, norm in zip(self.convs, self.norms):
            if self.model_type == "gine":
                x = conv(x, batch.edge_index, edge_attr)
            else:
                x = conv(x, batch.edge_index)
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        if self.pooling == "mean":
            h = global_mean_pool(x, batch.batch)
        else:
            h = global_add_pool(x, batch.batch)

        logits = self.classifier(h)
        z = F.normalize(self.projector(h), dim=-1)
        return logits, z, h


class WLContrastiveLoss(nn.Module):
    def __init__(
        self,
        *,
        kernels: torch.Tensor,
        class_weights: torch.Tensor,
        hard_threshold: float,
        tau: float,
        wl_tau: float,
        hard_logit_boost: float,
        hard_margin: float,
        hard_margin_weight: float,
    ) -> None:
        super().__init__()
        self.register_buffer("kernels", kernels.float())
        self.register_buffer("class_weights", class_weights.float())
        self.hard_threshold = float(hard_threshold)
        self.tau = tau
        self.wl_tau = wl_tau
        self.hard_logit_boost = hard_logit_boost
        self.hard_margin = hard_margin
        self.hard_margin_weight = hard_margin_weight

    def forward(self, z: torch.Tensor, y: torch.Tensor, matrix_id: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        batch_size = z.size(0)
        zero = z.sum() * 0.0
        if batch_size < 2:
            return zero, {"contrastive": 0.0, "hard_margin": 0.0, "hard_pairs": 0.0}

        ids = matrix_id.view(-1).long()
        y = y.view(-1).long()
        eye = torch.eye(batch_size, dtype=torch.bool, device=z.device)
        valid = ~eye
        same = y[:, None] == y[None, :]
        pos_mask = same & valid
        neg_mask = (~same) & valid

        batch_kernels = self.kernels[:, ids][:, :, ids]
        anchor_weights = self.class_weights[y]
        wl_pair = torch.einsum("bo,obp->bp", anchor_weights, batch_kernels).clamp(0.0, 1.0)

        cosine = z @ z.t()
        logits = cosine / self.tau

        denom = max(1.0e-6, 1.0 - self.hard_threshold)
        hard_strength = torch.zeros_like(wl_pair)
        hard_strength[neg_mask] = F.relu((wl_pair[neg_mask] - self.hard_threshold) / denom)
        hard_strength = hard_strength.clamp(max=1.0)
        logits = logits + self.hard_logit_boost * hard_strength
        logits = logits.masked_fill(~valid, -1.0e9)

        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        pos_scores = torch.exp(wl_pair / self.wl_tau) * pos_mask.float()
        pos_norm = pos_scores.sum(dim=1, keepdim=True)
        usable = pos_norm.squeeze(1) > 1.0e-12
        if usable.any():
            q = pos_scores / (pos_norm + 1.0e-12)
            contrastive = -(q[usable] * log_prob[usable]).sum(dim=1).mean()
        else:
            contrastive = zero

        hard_pair_mask = neg_mask & (hard_strength > 0)
        if hard_pair_mask.any():
            margin_violation = F.relu(cosine[hard_pair_mask] - self.hard_margin).pow(2)
            hard_margin = (
                hard_strength[hard_pair_mask] * margin_violation
            ).sum() / (hard_strength[hard_pair_mask].sum() + 1.0e-12)
        else:
            hard_margin = zero

        total = contrastive + self.hard_margin_weight * hard_margin
        metrics = {
            "contrastive": float(contrastive.detach().cpu()),
            "hard_margin": float(hard_margin.detach().cpu()),
            "hard_pairs": float(hard_pair_mask.sum().detach().cpu()),
        }
        return total, metrics


def preprocess_data_list(
    dataset: TUDataset,
    selected: np.ndarray,
    *,
    dataset_name: str,
    model_type: str,
    degree_cap: int,
    feature_policy: str,
) -> tuple[list, int, int]:
    data_list = []
    if feature_policy == "auto":
        feature_policy = "gin-paper"
    reddit_names = {"REDDIT-BINARY", "REDDIT-MULTI-5K", "REDDIT-MULTI-12K"}
    degree_feature_names = {"IMDB-BINARY", "IMDB-MULTI", "COLLAB"}
    for local_id, global_id in enumerate(selected):
        data = dataset[int(global_id)].clone()
        if feature_policy == "gin-paper" and dataset_name in reddit_names:
            data.x = torch.ones((int(data.num_nodes), 1), dtype=torch.float)
        elif data.x is None:
            degree = torch.bincount(data.edge_index[0], minlength=int(data.num_nodes)).long()
            degree = torch.clamp(degree, max=degree_cap)
            data.x = F.one_hot(degree, num_classes=degree_cap + 1).float()
        elif feature_policy == "degree" or (
            feature_policy == "gin-paper" and dataset_name in degree_feature_names and dataset.num_features == 0
        ):
            degree = torch.bincount(data.edge_index[0], minlength=int(data.num_nodes)).long()
            degree = torch.clamp(degree, max=degree_cap)
            data.x = F.one_hot(degree, num_classes=degree_cap + 1).float()
        elif feature_policy == "constant":
            data.x = torch.ones((int(data.num_nodes), 1), dtype=torch.float)
        else:
            data.x = data.x.float()

        if model_type == "gine":
            if getattr(data, "edge_attr", None) is None:
                data.edge_attr = torch.ones((data.edge_index.size(1), 1), dtype=torch.float)
            else:
                edge_attr = data.edge_attr
                if edge_attr.dim() == 1:
                    edge_attr = edge_attr.view(-1, 1)
                data.edge_attr = edge_attr.float()

        data.y = data.y.view(-1).long()
        data.matrix_id = torch.tensor([local_id], dtype=torch.long)
        data.graph_id = torch.tensor([int(global_id)], dtype=torch.long)
        data_list.append(data)

    in_dim = int(data_list[0].x.size(-1))
    if model_type == "gine":
        edge_dim = int(data_list[0].edge_attr.size(-1))
    else:
        edge_dim = 0
    return data_list, in_dim, edge_dim


def compute_class_weights(
    kernels: list[np.ndarray],
    labels: np.ndarray,
    *,
    score_floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    num_orders = len(kernels)
    num_classes = int(labels.max()) + 1
    scores = np.zeros((num_classes, num_orders), dtype=np.float64)
    weights = np.zeros((num_classes, num_orders), dtype=np.float64)

    for label in range(num_classes):
        class_mask = labels == label
        other_mask = ~class_mask
        n_class = int(np.sum(class_mask))
        for order_idx, kernel in enumerate(kernels):
            if n_class >= 2:
                block = kernel[np.ix_(class_mask, class_mask)]
                same_values = block[~np.eye(n_class, dtype=bool)]
            else:
                same_values = np.array([], dtype=np.float64)
            diff_values = kernel[np.ix_(class_mask, other_mask)].reshape(-1)
            if len(same_values) == 0 or len(diff_values) == 0:
                score = 0.0
            else:
                score = float(np.mean(same_values) - np.mean(diff_values))
            scores[label, order_idx] = max(0.0, score)

        adjusted = scores[label] + score_floor
        if adjusted.sum() <= 0:
            weights[label] = np.ones(num_orders, dtype=np.float64) / num_orders
        else:
            weights[label] = adjusted / adjusted.sum()

    return scores, weights


def compute_hard_threshold(
    kernels: list[np.ndarray],
    labels: np.ndarray,
    class_weights: np.ndarray,
    *,
    quantile: float,
) -> float:
    values: list[float] = []
    stacked = np.stack(kernels, axis=0)
    for i, label in enumerate(labels):
        weighted = np.einsum("o,o j->j", class_weights[int(label)], stacked[:, i, :])
        diff = labels != label
        values.extend(weighted[diff].tolist())
    if not values:
        return 1.0
    return float(np.quantile(np.asarray(values, dtype=np.float64), quantile))


def compute_wl_bundle(
    dataset: TUDataset,
    selected: np.ndarray,
    labels: np.ndarray,
    *,
    orders: list[int],
    h1: int,
    h2: int,
    h3: int,
    max_3wl_nodes: int,
    score_floor: float,
    hard_quantile: float,
    out_prefix: Path,
) -> dict:
    graphs = [build_adj_list(dataset[int(i)]) for i in selected]
    max_nodes = max(len(graph) for graph in graphs) if graphs else 0
    if 3 in orders and max_nodes > max_3wl_nodes:
        raise RuntimeError(
            f"3-WL requested but selected max_nodes={max_nodes} exceeds --max-3wl-nodes={max_3wl_nodes}"
        )

    kernels: list[np.ndarray] = []
    raw_kernels: list[np.ndarray] = []
    analyses: dict[str, dict] = {}
    for order in orders:
        if order == 1:
            features = wl1_features(graphs, h1)
        elif order == 2:
            features = wl2_features(graphs, h2)
        elif order == 3:
            features = wl3_features(graphs, h3)
        else:
            raise ValueError(f"unsupported WL order: {order}")
        raw_kernel, norm_kernel = kernel_from_features(features)
        raw_kernels.append(raw_kernel)
        kernels.append(norm_kernel)
        analyses[f"{order}-WL"] = analyze_kernel(norm_kernel, labels, f"{order}-WL")

    informative_scores, class_weights = compute_class_weights(kernels, labels, score_floor=score_floor)
    hard_threshold = compute_hard_threshold(kernels, labels, class_weights, quantile=hard_quantile)

    npz_path = out_prefix.with_suffix(".npz")
    save_dict = {
        "ids": selected,
        "labels": labels,
        "orders": np.asarray(orders, dtype=int),
        "informative_scores": informative_scores,
        "class_weights": class_weights,
        "hard_threshold": np.asarray([hard_threshold], dtype=np.float64),
    }
    for order, raw_kernel, norm_kernel in zip(orders, raw_kernels, kernels):
        save_dict[f"K_{order}wl"] = raw_kernel
        save_dict[f"Knorm_{order}wl"] = norm_kernel
    np.savez_compressed(npz_path, **save_dict)

    metadata_path = out_prefix.with_suffix(".json")
    metadata = {
        "orders": orders,
        "h": {"1": h1, "2": h2, "3": h3},
        "max_nodes": int(max_nodes),
        "score_floor": score_floor,
        "hard_quantile": hard_quantile,
        "hard_threshold": hard_threshold,
        "label_distribution": label_distribution(labels),
        "analyses": analyses,
        "npz": str(npz_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "kernels": kernels,
        "orders": orders,
        "informative_scores": informative_scores,
        "class_weights": class_weights,
        "hard_threshold": hard_threshold,
        "npz": npz_path,
        "metadata": metadata_path,
        "analyses": analyses,
    }


@dataclass
class TrainRecord:
    dataset: str
    model: str
    variant: str
    total_graphs: int
    selected_graphs: int
    class_distribution: str
    max_nodes_selected: int
    edge_features: int
    node_features: int
    splits: int
    epochs: int
    batch_size: int
    test_acc_mean: float
    test_acc_std: float
    val_acc_mean: float
    val_acc_std: float
    train_seconds: float
    wl_npz: str


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    for batch in loader:
        batch = batch.to(device)
        logits, _, _ = model(batch)
        y = batch.y.view(-1).long()
        loss = F.cross_entropy(logits, y, reduction="sum")
        total_loss += float(loss.detach().cpu())
        pred = logits.argmax(dim=-1)
        correct += int((pred == y).sum().detach().cpu())
        total += int(y.numel())
    if total == 0:
        return 0.0, 0.0
    return correct / total, total_loss / total


def train_variant(
    *,
    dataset_name: str,
    data_list: list,
    labels: np.ndarray,
    model_type: str,
    in_dim: int,
    edge_dim: int,
    num_classes: int,
    wl_bundle: dict | None,
    use_contrastive: bool,
    args,
    out_dir: Path,
    device: torch.device,
) -> TrainRecord:
    split_tests: list[float] = []
    split_vals: list[float] = []
    start = time.time()

    if use_contrastive:
        kernels_tensor = torch.tensor(np.stack(wl_bundle["kernels"], axis=0), dtype=torch.float, device=device)
        class_weights_tensor = torch.tensor(wl_bundle["class_weights"], dtype=torch.float, device=device)
        contrastive_loss = WLContrastiveLoss(
            kernels=kernels_tensor,
            class_weights=class_weights_tensor,
            hard_threshold=wl_bundle["hard_threshold"],
            tau=args.contrastive_tau,
            wl_tau=args.wl_tau,
            hard_logit_boost=args.hard_logit_boost,
            hard_margin=args.hard_margin,
            hard_margin_weight=args.hard_margin_weight,
        ).to(device)
    else:
        contrastive_loss = None

    if args.cv_folds > 1:
        splits = stratified_kfold(labels, args.cv_folds, seed=args.seed, protocol=args.cv_protocol)
    else:
        splits = [
            stratified_split(
                labels,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                seed=args.seed + split,
            )
            for split in range(args.splits)
        ]

    for split, (train_idx, val_idx, test_idx) in enumerate(splits):
        seed_everything(args.seed + split)
        train_loader = DataLoader([data_list[i] for i in train_idx], batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader([data_list[i] for i in val_idx], batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader([data_list[i] for i in test_idx], batch_size=args.batch_size, shuffle=False)

        social_datasets = {"COLLAB", "IMDB-BINARY", "IMDB-MULTI", "REDDIT-BINARY", "REDDIT-MULTI-5K"}
        pooling = args.pooling
        if pooling == "auto":
            pooling = "mean" if dataset_name in social_datasets else "add"

        model = GraphClassifier(
            model_type=model_type,
            in_dim=in_dim,
            edge_dim=max(1, edge_dim),
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_classes=num_classes,
            dropout=args.dropout,
            pooling=pooling,
            projection_dim=args.projection_dim,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.lr_decay_step,
            gamma=args.lr_decay_gamma,
        )

        best_val = -1.0
        best_test = 0.0
        for epoch in range(1, args.epochs + 1):
            model.train()
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                logits, z, _ = model(batch)
                y = batch.y.view(-1).long()
                loss = F.cross_entropy(logits, y)
                if use_contrastive and contrastive_loss is not None:
                    wl_loss, _ = contrastive_loss(z, y, batch.matrix_id)
                    loss = loss + args.contrastive_weight * wl_loss
                loss.backward()
                optimizer.step()

            val_acc, _ = evaluate(model, val_loader, device)
            test_acc, _ = evaluate(model, test_loader, device)
            if val_acc >= best_val:
                best_val = val_acc
                best_test = test_acc
                if args.save_models:
                    model_path = out_dir / f"{safe_name(dataset_name)}_{model_type}_{'wlcl' if use_contrastive else 'baseline'}_split{split}.pt"
                    torch.save(model.state_dict(), model_path)
            scheduler.step()

        split_vals.append(best_val)
        split_tests.append(best_test)
        print(
            f"{dataset_name}/{model_type}/{'wlcl' if use_contrastive else 'baseline'} "
            f"fold {split + 1}/{len(splits)}: best_val={best_val:.4f}, test_at_best_val={best_test:.4f}",
            flush=True,
        )

    elapsed = time.time() - start
    variant = "wlcl" if use_contrastive else "baseline"
    return TrainRecord(
        dataset=dataset_name,
        model=model_type,
        variant=variant,
        total_graphs=0,
        selected_graphs=len(data_list),
        class_distribution=label_distribution(labels),
        max_nodes_selected=max(int(data.num_nodes) for data in data_list),
        edge_features=edge_dim,
        node_features=in_dim,
        splits=len(splits),
        epochs=args.epochs,
        batch_size=args.batch_size,
        test_acc_mean=float(np.mean(split_tests)),
        test_acc_std=float(np.std(split_tests)),
        val_acc_mean=float(np.mean(split_vals)),
        val_acc_std=float(np.std(split_vals)),
        train_seconds=elapsed,
        wl_npz=str(wl_bundle["npz"]) if wl_bundle else "",
    )


def resolve_models(requested: str, dataset: TUDataset) -> list[str]:
    if requested == "auto":
        return ["gine"] if dataset.num_edge_features > 0 else ["gin"]
    if requested == "both":
        return ["gin", "gine"]
    return [requested]


def write_summary_csv(records: list[TrainRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(records[0]).keys()))
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def write_report(records: list[TrainRecord], process_log: list[str], args, out_dir: Path, failures: list[dict]) -> Path:
    report_path = out_dir / "GIN_GINE_WL_REPORT.md"
    lines: list[str] = [
        "# GIN/GINE + WL-Guided Contrastive Learning Report",
        "",
        "## Programming / Run Record",
        "",
    ]
    for item in process_log:
        lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "## Assumed Formulas",
            "",
            "The shared encoder follows the requested Figure 3 structure: `G -> encoder -> h_G`, then `h_G -> classifier -> y_hat` and `h_G -> projection head -> z_G`.",
            "",
            "For class `c` and WL order `k`, informativeness is computed as:",
            "",
            "```text",
            "s_{c,k} = max(0, mean K_k(i,j | y_i=y_j=c, i!=j) - mean K_k(i,j | y_i=c, y_j!=c))",
            "```",
            "",
            "Class-specific WL weights are normalized informativeness scores with a small floor:",
            "",
            "```text",
            "alpha_{c,k} = (s_{c,k} + eps_wl) / sum_l (s_{c,l} + eps_wl)",
            "```",
            "",
            "For anchor `i`, the WL target similarity to graph `j` is:",
            "",
            "```text",
            "W_{i,j} = sum_k alpha_{y_i,k} K_k(i,j)",
            "```",
            "",
            "Positive probabilities inside a batch use same-label pairs only:",
            "",
            "```text",
            "q_{i,j} = exp(W_{i,j} / tau_wl) / sum_{p: y_p=y_i, p!=i} exp(W_{i,p} / tau_wl)",
            "L_wl-pos = - mean_i sum_j q_{i,j} log softmax((z_i dot z_j) / tau)_j",
            "```",
            "",
            "Hard negatives are different-label pairs whose `W_{i,j}` is above the configured dataset quantile. Their logits receive an extra denominator boost, and an additional margin term pushes cosine similarity below `m`:",
            "",
            "```text",
            "r_{i,j} = clip((W_{i,j} - q_hard) / (1 - q_hard), 0, 1)",
            "logit_{i,j} += beta_hard r_{i,j}  for y_i != y_j",
            "L_hard = mean_{hard i,j} r_{i,j} max(0, cos(z_i,z_j) - m)^2",
            "L_total = CE(y_hat, y) + lambda_contrastive * (L_wl-pos + lambda_hard * L_hard)",
            "```",
            "",
            "During inference only the classifier head is used.",
            "",
            "## Configuration",
            "",
            f"- Datasets: {', '.join(args.datasets)}",
            f"- Mode: {args.mode}",
            f"- Models: {args.models}",
            f"- Epochs: {args.epochs}",
            f"- Splits: {args.splits}",
            f"- CV folds: {args.cv_folds}",
            f"- CV protocol: {args.cv_protocol}",
            f"- Batch size: {args.batch_size}",
            f"- Hidden dim / layers: {args.hidden_dim} / {args.num_layers}",
            f"- Feature policy: {args.feature_policy}",
            f"- Pooling: {args.pooling}",
            f"- WL orders: {', '.join(str(x) for x in args.wl_orders)}",
            f"- WL h1/h2/h3: {args.h1}/{args.h2}/{args.h3}",
            f"- Max graphs: {args.max_graphs}",
            f"- Max nodes: {args.max_nodes}",
            f"- Max 3-WL nodes: {args.max_3wl_nodes}",
            f"- Contrastive weight: {args.contrastive_weight}",
            f"- Hard negative quantile: {args.hard_quantile}",
            "",
            "## Performance",
            "",
            "| Dataset | Model | Variant | Graphs | Labels | Test Acc | Val Acc | Seconds | WL Cache |",
            "|---|---|---|---:|---|---:|---:|---:|---|",
        ]
    )

    for record in records:
        lines.append(
            "| "
            + " | ".join(
                [
                    record.dataset,
                    record.model,
                    record.variant,
                    str(record.selected_graphs),
                    record.class_distribution,
                    f"{format_float(record.test_acc_mean)} +/- {format_float(record.test_acc_std)}",
                    f"{format_float(record.val_acc_mean)} +/- {format_float(record.val_acc_std)}",
                    format_float(record.train_seconds, 1),
                    f"`{record.wl_npz}`" if record.wl_npz else "",
                ]
            )
            + " |"
        )

    if failures:
        lines.extend(["", "## Failures / Skips", ""])
        for failure in failures:
            lines.append(f"- {failure['dataset']}: {failure['message']}")

    lines.extend(
        [
            "",
            "## Output Files",
            "",
            f"- Summary CSV: `{(out_dir / 'summary.csv').as_posix()}`",
            f"- Summary JSON: `{(out_dir / 'summary.json').as_posix()}`",
            f"- This report: `{report_path.as_posix()}`",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--data-root", type=Path, default=Path("data/TUDataset"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/gin_gine_wl"))
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--mode", choices=["baseline", "wlcl", "both"], default="both")
    parser.add_argument("--models", choices=["auto", "gin", "gine", "both"], default="auto")
    parser.add_argument("--max-graphs", type=int, default=None)
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--degree-cap", type=int, default=100)
    parser.add_argument("--feature-policy", choices=["auto", "gin-paper", "degree", "constant", "provided"], default="gin-paper")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--splits", type=int, default=1)
    parser.add_argument("--cv-folds", type=int, default=0)
    parser.add_argument("--cv-protocol", choices=["nested", "paper"], default="nested")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--pooling", choices=["auto", "add", "mean"], default="auto")
    parser.add_argument("--projection-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr-decay-step", type=int, default=50)
    parser.add_argument("--lr-decay-gamma", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--wl-orders", nargs="*", type=int, default=[1, 2, 3])
    parser.add_argument("--h1", type=int, default=3)
    parser.add_argument("--h2", type=int, default=1)
    parser.add_argument("--h3", type=int, default=1)
    parser.add_argument("--max-3wl-nodes", type=int, default=18)
    parser.add_argument("--wl-score-floor", type=float, default=0.02)
    parser.add_argument("--contrastive-weight", type=float, default=0.1)
    parser.add_argument("--contrastive-tau", type=float, default=0.2)
    parser.add_argument("--wl-tau", type=float, default=0.2)
    parser.add_argument("--hard-quantile", type=float, default=0.9)
    parser.add_argument("--hard-logit-boost", type=float, default=1.0)
    parser.add_argument("--hard-margin", type=float, default=0.0)
    parser.add_argument("--hard-margin-weight", type=float, default=1.0)
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument("--no-cuda", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_name = args.run_name or time.strftime("%Y%m%d_%H%M%S")
    out_dir = args.results_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    process_log = [
        f"Using device: {device}",
        "Using PyG GINConv/GINEConv as the local GIN/GINE implementation.",
        "Baseline variant optimizes only cross-entropy.",
        "WLCL variant adds the Figure-3 projection head and WL-guided contrastive loss.",
    ]
    if device.type == "cpu":
        process_log.append("Torch reports a CPU device in this environment; reduce epochs/batch size for quick checks.")

    records: list[TrainRecord] = []
    failures: list[dict] = []
    wants_wl = args.mode in {"wlcl", "both"}

    for dataset_name in args.datasets:
        try:
            dataset = TUDataset(root=str(args.data_root), name=dataset_name)
            labels_all = np.array([int(dataset[i].y.item()) for i in range(len(dataset))], dtype=int)
            sizes = np.array([int(dataset[i].num_nodes) for i in range(len(dataset))], dtype=int)
            effective_max_nodes = args.max_nodes
            if wants_wl and 3 in args.wl_orders and effective_max_nodes is None:
                effective_max_nodes = args.max_3wl_nodes
                process_log.append(
                    f"{dataset_name}: applied max_nodes={effective_max_nodes} so exact 3-WL stays bounded."
                )

            selected, skipped_by_size = select_indices(
                labels_all,
                sizes,
                max_graphs=args.max_graphs,
                max_nodes=effective_max_nodes,
                seed=args.seed,
            )
            if len(selected) < 4 or len(np.unique(labels_all[selected])) < 2:
                raise RuntimeError(
                    f"not enough selected graphs/classes after max_nodes={effective_max_nodes}; selected={len(selected)}"
                )

            labels = labels_all[selected]
            process_log.append(
                f"{dataset_name}: selected {len(selected)}/{len(dataset)} graphs; labels {label_distribution(labels)}; skipped_by_size={skipped_by_size}."
            )

            wl_bundle = None
            if wants_wl:
                wl_prefix = out_dir / f"wl_{safe_name(dataset_name)}"
                wl_bundle = compute_wl_bundle(
                    dataset,
                    selected,
                    labels,
                    orders=args.wl_orders,
                    h1=args.h1,
                    h2=args.h2,
                    h3=args.h3,
                    max_3wl_nodes=args.max_3wl_nodes,
                    score_floor=args.wl_score_floor,
                    hard_quantile=args.hard_quantile,
                    out_prefix=wl_prefix,
                )
                process_log.append(
                    f"{dataset_name}: saved WL cache to {wl_bundle['npz']} with hard_threshold={wl_bundle['hard_threshold']:.4f}."
                )

            for model_type in resolve_models(args.models, dataset):
                data_list, in_dim, edge_dim = preprocess_data_list(
                    dataset,
                    selected,
                    dataset_name=dataset_name,
                    model_type=model_type,
                    degree_cap=args.degree_cap,
                    feature_policy=args.feature_policy,
                )
                variants: Iterable[bool]
                if args.mode == "baseline":
                    variants = [False]
                elif args.mode == "wlcl":
                    variants = [True]
                else:
                    variants = [False, True]

                for use_contrastive in variants:
                    record = train_variant(
                        dataset_name=dataset_name,
                        data_list=data_list,
                        labels=labels,
                        model_type=model_type,
                        in_dim=in_dim,
                        edge_dim=edge_dim,
                        num_classes=int(dataset.num_classes),
                        wl_bundle=wl_bundle,
                        use_contrastive=use_contrastive,
                        args=args,
                        out_dir=out_dir,
                        device=device,
                    )
                    record.total_graphs = len(dataset)
                    records.append(record)
                    process_log.append(
                        f"{dataset_name}/{model_type}/{record.variant}: test_acc={record.test_acc_mean:.4f} +/- {record.test_acc_std:.4f}."
                    )
                    if records:
                        write_summary_csv(records, out_dir / "summary.partial.csv")
                        (out_dir / "summary.partial.json").write_text(
                            json.dumps([asdict(item) for item in records], indent=2),
                            encoding="utf-8",
                        )
        except Exception as exc:
            failures.append({"dataset": dataset_name, "message": str(exc)})
            process_log.append(f"{dataset_name}: FAILED/SKIPPED: {exc}")

    if not records:
        raise RuntimeError(f"no successful runs; failures={failures}")

    summary_csv = out_dir / "summary.csv"
    summary_json = out_dir / "summary.json"
    write_summary_csv(records, summary_csv)
    summary_json.write_text(json.dumps([asdict(record) for record in records], indent=2), encoding="utf-8")
    report_path = write_report(records, process_log, args, out_dir, failures)
    print(f"Saved summary CSV to {summary_csv}")
    print(f"Saved summary JSON to {summary_json}")
    print(f"Saved report to {report_path}")
    if failures:
        print("Failures/skips:")
        for failure in failures:
            print(f"  {failure['dataset']}: {failure['message']}")


if __name__ == "__main__":
    main()
