from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.nn.utils import clip_grad_norm_
from torch_geometric.loader import DataLoader

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baseline_comparison.data import PROJECT_ROOT, PackedBaselineDataset
from baseline_comparison.models import build_model, optimizer_for


MODEL_NAMES = ("gin_scratch", "attrmasking", "mgssl", "molclr_scratch", "molclr")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def macro_auc(labels: np.ndarray, scores: np.ndarray) -> Tuple[float, List[float | None]]:
    if labels.ndim == 1:
        labels = labels[:, None]
    if scores.ndim == 1:
        scores = scores[:, None]
    per_task: List[float | None] = []
    for task in range(labels.shape[1]):
        valid = np.isfinite(labels[:, task])
        y = labels[valid, task]
        if len(y) == 0 or np.unique(y).size < 2:
            per_task.append(None)
        else:
            per_task.append(float(roc_auc_score(y, scores[valid, task])))
    finite = [value for value in per_task if value is not None]
    return (float(np.mean(finite)) if finite else float("nan")), per_task


def positive_weights(dataset: PackedBaselineDataset, indices: np.ndarray) -> torch.Tensor:
    labels = np.asarray(dataset.labels[indices], dtype=np.float32)
    if labels.ndim == 1:
        labels = labels[:, None]
    weights = []
    for task in range(labels.shape[1]):
        valid = np.isfinite(labels[:, task])
        positives = int(np.sum(labels[valid, task] == 1))
        negatives = int(np.sum(labels[valid, task] == 0))
        weights.append(float(negatives / positives) if positives and negatives else 1.0)
    return torch.tensor(weights, dtype=torch.float32)


def masked_loss(logits: torch.Tensor, labels: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    labels = labels.view_as(logits)
    valid = torch.isfinite(labels)
    targets = torch.where(valid, labels, torch.zeros_like(labels))
    loss = F.binary_cross_entropy_with_logits(
        logits.float(), targets.float(), reduction="none", pos_weight=pos_weight
    )
    return (loss * valid).sum() / valid.sum().clamp_min(1)


@torch.no_grad()
def predict(model, loader, device: torch.device) -> Dict[str, np.ndarray | float | List]:
    model.eval()
    labels, scores, indices = [], [], []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        labels.append(batch.y.view_as(logits).cpu().numpy())
        scores.append(torch.sigmoid(logits.float()).cpu().numpy())
        indices.append(batch.sample_id.view(-1).cpu().numpy())
    label_array = np.concatenate(labels, axis=0)
    score_array = np.concatenate(scores, axis=0)
    index_array = np.concatenate(indices, axis=0)
    auc, per_task = macro_auc(label_array, score_array)
    return {
        "roc_auc": auc,
        "per_task_roc_auc": per_task,
        "labels": label_array,
        "scores": score_array,
        "indices": index_array,
    }


def make_loader(
    dataset: PackedBaselineDataset,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
    workers: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    subset = torch.utils.data.Subset(dataset, indices.tolist())
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )


def train(args: argparse.Namespace) -> Path:
    seed_everything(args.seed)
    device = torch.device(args.device)
    dataset = PackedBaselineDataset(args.dataset)
    train_indices = dataset.indices_for_split("train")
    valid_indices = dataset.indices_for_split("valid")
    test_indices = dataset.indices_for_split("test")
    loaders = {
        "train": make_loader(dataset, train_indices, args.batch_size, True, args.seed, args.workers),
        "valid": make_loader(dataset, valid_indices, args.batch_size, False, args.seed, args.workers),
        "test": make_loader(dataset, test_indices, args.batch_size, False, args.seed, args.workers),
    }

    output = (
        PROJECT_ROOT
        / "baseline_comparison"
        / "artifacts"
        / "runs"
        / args.dataset
        / args.model
        / f"seed_{args.seed}"
    )
    metrics_path = output / "metrics.json"
    if metrics_path.exists() and not args.force:
        print(f"SKIP {metrics_path}")
        return metrics_path
    output.mkdir(parents=True, exist_ok=True)

    model, init_info = build_model(args.model, dataset.num_tasks)
    model.to(device)
    optimizer = optimizer_for(args.model, model)
    pos_weight = positive_weights(dataset, train_indices).to(device)
    use_amp = device.type == "cuda" and args.amp == "bf16"

    history: List[Dict] = []
    best_auc = -float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    started = time.time()
    best_path = output / "best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        example_count = 0
        for batch in loaders["train"]:
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            amp_context = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if use_amp
                else nullcontext()
            )
            with amp_context:
                logits = model(batch)
                loss = masked_loss(logits, batch.y, pos_weight)
            loss.backward()
            clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            count = int(batch.num_graphs)
            loss_sum += float(loss.detach()) * count
            example_count += count

        valid = predict(model, loaders["valid"], device)
        valid_auc = float(valid["roc_auc"])
        improved = np.isfinite(valid_auc) and valid_auc > best_auc + 1e-12
        if improved:
            best_auc = valid_auc
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                    "epoch": epoch,
                    "valid_roc_auc": valid_auc,
                    "initialization": init_info,
                    "args": vars(args),
                },
                best_path,
            )
        else:
            epochs_without_improvement += 1
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(example_count, 1),
            "valid_roc_auc": valid_auc,
            "is_best": bool(improved),
        }
        history.append(row)
        print(
            f"{args.dataset}/{args.model}/seed_{args.seed} epoch={epoch:03d} "
            f"loss={row['train_loss']:.6f} val_auc={valid_auc:.6f} best={best_auc:.6f}",
            flush=True,
        )
        if (
            epoch >= args.min_epochs
            and epochs_without_improvement >= args.early_stopping_patience
        ):
            break

    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    valid = predict(model, loaders["valid"], device)
    test = predict(model, loaders["test"], device)
    np.savez_compressed(
        output / "test_predictions.npz",
        indices=test["indices"],
        labels=test["labels"],
        scores=test["scores"],
    )
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    metrics = {
        "dataset": args.dataset,
        "model": args.model,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "valid_roc_auc": float(valid["roc_auc"]),
        "test_roc_auc": float(test["roc_auc"]),
        "valid_per_task_roc_auc": valid["per_task_roc_auc"],
        "test_per_task_roc_auc": test["per_task_roc_auc"],
        "split_counts": {
            "train": int(len(train_indices)),
            "valid": int(len(valid_indices)),
            "test": int(len(test_indices)),
        },
        "max_atoms": 100,
        "initialization": init_info,
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "training_seconds": time.time() - started,
        "selection_rule": "maximum validation macro ROC-AUC; test evaluated once",
        "pos_weight": pos_weight.detach().cpu().tolist(),
        "args": vars(args),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, sort_keys=True), flush=True)
    return metrics_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--amp", choices=("bf16", "none"), default="bf16")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
