from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler

from .config import canonical_config, load_config, project_path
from .dataset import (
    PackedMoleculeDataset,
    PairBudgetBatchSampler,
    collate_dense,
    collate_sparse,
    move_batch,
)
from .downstream import downstream_task_names
from .metrics import best_f1_thresholds, multitask_classification_metrics
from .models import build_model, parameter_count
from .training import (
    _atomic_torch_save,
    _autocast_context,
    _gpu_memory_text,
    _loader_kwargs,
    _write_history,
    runtime_manifest,
    seed_everything,
)


MODELS = ("fg_ppgn", "ppgn", "gin_plus_rwse")
INITIALIZATIONS = ("pretrained", "scratch")


def load_pretraining_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return load_config(project_path(cfg, cfg["pretraining_config"]))


def downstream_run_dir(
    cfg: Dict[str, Any], dataset_name: str, model_name: str, initialization: str, seed: int
) -> Path:
    return (
        project_path(cfg, cfg["training"]["output_dir"])
        / dataset_name
        / model_name
        / initialization
        / f"seed_{int(seed)}"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def initialize_model(
    model: torch.nn.Module,
    cfg: Dict[str, Any],
    model_name: str,
    initialization: str,
) -> Dict[str, Any]:
    """Initialize a downstream model, deliberately replacing the task head.

    The ZINC label head is never copied: all non-``head.*`` tensors are loaded
    strictly by name and shape, while the freshly seeded downstream head stays
    untouched and is then optimized jointly with the backbone.
    """

    if initialization not in INITIALIZATIONS:
        raise ValueError(f"Unknown initialization: {initialization}")
    head_keys = sorted(key for key in model.state_dict() if key.startswith("head."))
    if not head_keys:
        raise RuntimeError(f"No head parameters found for {model_name}")
    if initialization == "scratch":
        return {
            "mode": "scratch",
            "pretrained_checkpoint": None,
            "pretrained_checkpoint_sha256": None,
            "source_epoch": None,
            "loaded_backbone_tensor_count": 0,
            "reinitialized_head_keys": head_keys,
        }

    checkpoint_path = project_path(cfg, cfg["pretrained_checkpoints"][model_name])
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Missing pretrained checkpoint: {checkpoint_path}. "
            "Run scripts/run_downstream_experiments.py so it can pretrain it first."
        )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source_state = checkpoint["model_state"]
    backbone_state = {
        key: value for key, value in source_state.items() if not key.startswith("head.")
    }
    current_state = model.state_dict()
    unexpected_source = sorted(set(backbone_state) - set(current_state))
    shape_mismatches = sorted(
        key
        for key, value in backbone_state.items()
        if key in current_state and tuple(value.shape) != tuple(current_state[key].shape)
    )
    if unexpected_source or shape_mismatches:
        raise RuntimeError(
            f"Incompatible checkpoint for {model_name}: "
            f"unexpected={unexpected_source}, shape_mismatches={shape_mismatches}"
        )
    incompatible = model.load_state_dict(backbone_state, strict=False)
    if sorted(incompatible.missing_keys) != head_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Backbone transfer was not strict for {model_name}: "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )
    return {
        "mode": "pretrained_backbone_finetune_all",
        "pretrained_checkpoint": str(checkpoint_path),
        "pretrained_checkpoint_sha256": _sha256(checkpoint_path),
        "source_epoch": int(checkpoint.get("epoch", -1)),
        "loaded_backbone_tensor_count": len(backbone_state),
        "reinitialized_head_keys": head_keys,
    }


def make_downstream_loaders(
    cfg: Dict[str, Any], dataset_name: str, model_name: str, seed: int
) -> Tuple[Dict[str, DataLoader], Dict[str, Any]]:
    root = project_path(cfg, cfg["datasets"][dataset_name]["processed_dir"])
    datasets = {
        split: PackedMoleculeDataset(root, split) for split in ("train", "valid", "test")
    }
    tcfg = cfg["training"]
    kwargs = _loader_kwargs(tcfg)
    loaders: Dict[str, DataLoader] = {}
    samplers: Dict[str, Any] = {}
    if model_name in ("fg_ppgn", "ppgn"):
        for split, dataset in datasets.items():
            sampler = PairBudgetBatchSampler(
                dataset.sizes,
                pair_budget=int(tcfg["dense_pair_token_budget"]),
                bucket_size=int(tcfg["dense_bucket_size"]),
                shuffle=split == "train",
                seed=int(seed) + {"train": 0, "valid": 1000, "test": 2000}[split],
            )
            samplers[split] = sampler
            loaders[split] = DataLoader(
                dataset, batch_sampler=sampler, collate_fn=collate_dense, **kwargs
            )
    else:
        for split, dataset in datasets.items():
            sampler = None
            if split == "train":
                # DistributedSampler also gives deterministic epoch-specific
                # shuffles with one replica, which makes interrupted runs exact.
                sampler = DistributedSampler(
                    dataset,
                    num_replicas=1,
                    rank=0,
                    shuffle=True,
                    seed=int(seed),
                    drop_last=False,
                )
            samplers[split] = sampler
            loaders[split] = DataLoader(
                dataset,
                batch_size=int(tcfg["sparse_batch_size"]),
                shuffle=False,
                sampler=sampler,
                drop_last=False,
                collate_fn=collate_sparse,
                **kwargs,
            )
    return loaders, samplers


def _masked_bce_with_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return mean, sum, and observed count for NaN-masked binary labels."""

    if logits.shape != labels.shape:
        raise ValueError(f"Logit/label shape mismatch: {logits.shape} vs {labels.shape}")
    observed = torch.isfinite(labels)
    targets = torch.nan_to_num(labels, nan=0.0)
    losses = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction="none"
    )
    loss_sum = (losses * observed).sum()
    observed_count = observed.sum()
    loss_mean = loss_sum / observed_count.clamp_min(1)
    return loss_mean, loss_sum, observed_count


def train_downstream_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    pos_weight: torch.Tensor,
    amp_mode: str,
    gradient_clip: float,
    epoch: int,
) -> Dict[str, float]:
    model.train()
    started = time.time()
    running_loss = 0.0
    observed_count = 0
    molecule_count = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step, cpu_batch in enumerate(loader, start=1):
        batch = move_batch(cpu_batch, device)
        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device, amp_mode):
            logits = model(batch)
            loss, loss_sum, batch_observed = _masked_bce_with_logits(
                logits, batch["labels"], pos_weight=pos_weight
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        running_loss += float(loss_sum.detach().item())
        observed_count += int(batch_observed.item())
        molecule_count += int(batch["labels"].shape[0])
        if step == 1 or step % 50 == 0 or step == len(loader):
            elapsed = max(time.time() - started, 1e-6)
            print(
                f"[train] epoch={epoch:03d} step={step:05d}/{len(loader):05d} "
                f"loss={running_loss / max(observed_count, 1):.5f} "
                f"local_rate={molecule_count / elapsed:.1f} mol/s "
                f"observed_labels={observed_count} {_gpu_memory_text(device)}",
                flush=True,
            )
    elapsed = time.time() - started
    return {
        "train_loss": running_loss / max(observed_count, 1),
        "train_samples": molecule_count,
        "train_observed_labels": observed_count,
        "train_seconds": elapsed,
        "train_molecules_per_second": molecule_count / max(elapsed, 1e-6),
        "gpu_peak_memory_gib": (
            torch.cuda.max_memory_allocated(device) / 2**30
            if device.type == "cuda"
            else 0.0
        ),
    }


@torch.no_grad()
def evaluate_downstream(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_mode: str,
    threshold: float | Sequence[float],
    task_names: Sequence[str],
    collect_embeddings: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    model.eval()
    started = time.time()
    local: Dict[str, List[np.ndarray]] = {
        "dataset_index": [],
        "raw_index": [],
        "labels": [],
        "probabilities": [],
    }
    if collect_embeddings:
        local["embeddings"] = []
    loss_sum = 0.0
    observed_count = 0
    for cpu_batch in loader:
        batch = move_batch(cpu_batch, device)
        with _autocast_context(device, amp_mode):
            output = model(batch, return_embedding=collect_embeddings)
            if collect_embeddings:
                logits, embeddings = output
            else:
                logits = output
            _, batch_loss_sum, batch_observed = _masked_bce_with_logits(
                logits, batch["labels"], pos_weight=None
            )
        probabilities = torch.sigmoid(logits.float())
        local["dataset_index"].append(batch["dataset_index"].cpu().numpy())
        local["raw_index"].append(batch["raw_index"].cpu().numpy())
        local["labels"].append(batch["labels"].cpu().numpy())
        local["probabilities"].append(probabilities.cpu().numpy())
        if collect_embeddings:
            local["embeddings"].append(embeddings.float().cpu().numpy())
        loss_sum += float(batch_loss_sum.item())
        observed_count += int(batch_observed.item())

    arrays = {key: np.concatenate(parts, axis=0) for key, parts in local.items()}
    order = np.argsort(arrays["dataset_index"], kind="stable")
    arrays = {key: value[order] for key, value in arrays.items()}
    metrics = multitask_classification_metrics(
        arrays["labels"],
        arrays["probabilities"],
        threshold=threshold,
        task_names=task_names,
    )
    elapsed = time.time() - started
    metrics["loss"] = loss_sum / max(observed_count, 1)
    metrics["evaluation_seconds"] = elapsed
    metrics["molecules_per_second"] = len(arrays["dataset_index"]) / max(
        elapsed, 1e-6
    )
    return metrics, arrays


def _save_downstream_predictions(
    path: Path, arrays: Dict[str, np.ndarray], task_names: Sequence[str]
) -> None:
    labels = np.asarray(arrays["labels"])
    probabilities = np.asarray(arrays["probabilities"])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if labels.ndim == 1:
            writer.writerow(("dataset_index", "raw_index", "label", "probability"))
            writer.writerows(
                zip(
                    arrays["dataset_index"].astype(np.int64),
                    arrays["raw_index"].astype(np.int64),
                    labels.astype(np.int64),
                    probabilities.astype(np.float64),
                )
            )
        else:
            writer.writerow(
                (
                    "dataset_index",
                    "raw_index",
                    "task_index",
                    "task",
                    "label",
                    "observed",
                    "probability",
                )
            )
            for molecule_index in range(labels.shape[0]):
                for task_index, task_name in enumerate(task_names):
                    label = labels[molecule_index, task_index]
                    writer.writerow(
                        (
                            int(arrays["dataset_index"][molecule_index]),
                            int(arrays["raw_index"][molecule_index]),
                            task_index,
                            task_name,
                            int(label) if np.isfinite(label) else "",
                            int(np.isfinite(label)),
                            float(probabilities[molecule_index, task_index]),
                        )
                    )
    if "embeddings" in arrays:
        np.save(path.with_name(path.stem + "_embeddings.npy"), arrays["embeddings"])


def _run_signature(
    cfg: Dict[str, Any],
    pretraining_cfg: Dict[str, Any],
    dataset_name: str,
    model_name: str,
    initialization: str,
    seed: int,
    initialization_manifest: Dict[str, Any],
) -> str:
    payload = {
        "downstream_config": canonical_config(cfg),
        "model_config": pretraining_cfg["models"][model_name],
        "dataset": dataset_name,
        "model": model_name,
        "initialization": initialization,
        "seed": int(seed),
        "pretrained_checkpoint_sha256": initialization_manifest.get(
            "pretrained_checkpoint_sha256"
        ),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def run_downstream_training(
    cfg: Dict[str, Any],
    dataset_name: str,
    model_name: str,
    initialization: str,
    seed: int,
) -> Dict[str, Any]:
    if dataset_name not in cfg["datasets"]:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}")
    if initialization not in INITIALIZATIONS:
        raise ValueError(f"Unknown initialization: {initialization}")

    seed_everything(int(seed), 0)
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        device = torch.device("cuda", 0)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    else:
        device = torch.device("cpu")

    tcfg = cfg["training"]
    task_names = downstream_task_names(cfg["datasets"][dataset_name])
    num_tasks = len(task_names)
    pretraining_cfg = load_pretraining_config(cfg)
    model_cfg = pretraining_cfg["models"][model_name]
    model = build_model(
        model_name,
        model_cfg,
        int(cfg["preprocessing"]["rwse_steps"]),
        num_tasks=num_tasks,
    )
    initialization_manifest = initialize_model(model, cfg, model_name, initialization)
    signature = _run_signature(
        cfg,
        pretraining_cfg,
        dataset_name,
        model_name,
        initialization,
        int(seed),
        initialization_manifest,
    )
    counts = parameter_count(model)
    run_dir = downstream_run_dir(
        cfg, dataset_name, model_name, initialization, int(seed)
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = runtime_manifest(device, 0, 1, cfg)
    manifest.update(
        {
            "dataset": dataset_name,
            "num_tasks": num_tasks,
            "task_names": task_names,
            "model_name": model_name,
            "model_config": model_cfg,
            "parameter_count": counts,
            "initialization": initialization_manifest,
            "seed": int(seed),
            "run_signature": signature,
        }
    )
    print("[parallel-config] " + json.dumps(manifest, ensure_ascii=False), flush=True)
    print(
        "[model-config] "
        + json.dumps(
            {
                "dataset": dataset_name,
                "num_tasks": num_tasks,
                "task_names": task_names,
                "name": model_name,
                "initialization": initialization,
                "seed": int(seed),
                **model_cfg,
                **counts,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    (run_dir / "runtime.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (run_dir / "initialization.json").write_text(
        json.dumps(initialization_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    model = model.to(device)
    loaders, samplers = make_downstream_loaders(
        cfg, dataset_name, model_name, int(seed)
    )
    train_dataset = loaders["train"].dataset
    train_labels = np.asarray(
        train_dataset.labels[train_dataset.indices], dtype=np.float32
    )
    train_labels_2d = train_labels[:, None] if train_labels.ndim == 1 else train_labels
    observed = np.isfinite(train_labels_2d)
    positives = np.where(observed, train_labels_2d, 0.0).sum(axis=0)
    negatives = observed.sum(axis=0) - positives
    if tcfg["positive_class_weight"] == "auto":
        pos_weight_value = np.divide(
            negatives,
            np.maximum(positives, 1.0),
            dtype=np.float64,
        ).astype(np.float32)
        pos_weight_value = np.where(positives > 0, pos_weight_value, 1.0)
    else:
        pos_weight_value = np.full(
            num_tasks, float(tcfg["positive_class_weight"]), dtype=np.float32
        )
    if num_tasks == 1:
        pos_weight_value = pos_weight_value[0]
    pos_weight = torch.as_tensor(pos_weight_value, dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["learning_rate"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    epochs = int(tcfg["epochs"])
    warmup = int(tcfg["warmup_epochs"])
    min_lr_ratio = float(tcfg["min_learning_rate"]) / float(tcfg["learning_rate"])

    def lr_factor(epoch_index: int) -> float:
        if epoch_index < warmup:
            return max((epoch_index + 1) / max(warmup, 1), min_lr_ratio)
        progress = (epoch_index - warmup) / max(epochs - warmup - 1, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)
    start_epoch, best_metric, patience_used = 1, -float("inf"), 0
    history: list[Dict[str, Any]] = []
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if bool(tcfg["resume"]) and last_path.exists():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        if checkpoint.get("run_signature") != signature:
            raise RuntimeError(
                f"Refusing to resume incompatible run at {last_path}; "
                "move the old run directory or restore its config."
            )
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_metric = float(checkpoint["best_metric"])
        patience_used = int(checkpoint.get("patience_used", 0))
        history = checkpoint.get("history", [])
        print(f"[resume] {last_path} -> epoch {start_epoch}", flush=True)

    training_started = time.time()
    for epoch in range(start_epoch, epochs + 1):
        sampler = samplers["train"]
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        train_stats = train_downstream_epoch(
            model,
            loaders["train"],
            optimizer,
            device,
            pos_weight,
            str(tcfg["amp"]),
            float(tcfg["gradient_clip"]),
            epoch,
        )
        valid_metrics, _ = evaluate_downstream(
            model,
            loaders["valid"],
            device,
            str(tcfg["amp"]),
            threshold=0.5,
            task_names=task_names,
        )
        scheduler.step()
        row = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            **train_stats,
            **{
                f"valid_{key}": value
                for key, value in valid_metrics.items()
                if isinstance(value, (int, float))
            },
        }
        history.append(row)
        monitored = float(valid_metrics[str(tcfg["monitor"])])
        if not np.isfinite(monitored):
            raise RuntimeError(
                f"No validation task has a finite {tcfg['monitor']} for {dataset_name}"
            )
        improved = monitored > best_metric + 1e-6
        if improved:
            best_metric = monitored
            patience_used = 0
        else:
            patience_used += 1
        payload = {
            "epoch": epoch,
            "dataset": dataset_name,
            "model_name": model_name,
            "initialization": initialization,
            "seed": int(seed),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_metric": best_metric,
            "patience_used": patience_used,
            "history": history,
            "run_signature": signature,
            "initialization_manifest": initialization_manifest,
            "config": canonical_config(cfg),
            "runtime": manifest,
        }
        _atomic_torch_save(payload, last_path)
        if improved:
            _atomic_torch_save(payload, best_path)
        _write_history(run_dir / "history.csv", history)
        with (run_dir / "progress.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"[epoch] dataset={dataset_name} model={model_name} init={initialization} "
            f"seed={seed} epoch={epoch:03d}/{epochs:03d} "
            f"train_loss={row['train_loss']:.5f} val_loss={row['valid_loss']:.5f} "
            f"val_roc_auc={row['valid_roc_auc']:.5f} "
            f"val_pr_auc={row['valid_pr_auc']:.5f} "
            f"lr={row['learning_rate']:.2e} improved={improved} "
            f"patience={patience_used}",
            flush=True,
        )
        if (
            epoch >= int(tcfg["min_epochs"])
            and patience_used >= int(tcfg["early_stopping_patience"])
        ):
            print(
                f"[early-stop] epoch={epoch} best_{tcfg['monitor']}={best_metric:.6f}",
                flush=True,
            )
            break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    valid_metrics, valid_arrays = evaluate_downstream(
        model,
        loaders["valid"],
        device,
        str(tcfg["amp"]),
        threshold=0.5,
        task_names=task_names,
    )
    selected_threshold = best_f1_thresholds(
        valid_arrays["labels"], valid_arrays["probabilities"]
    )
    valid_metrics = multitask_classification_metrics(
        valid_arrays["labels"],
        valid_arrays["probabilities"],
        selected_threshold,
        task_names=task_names,
    ) | {"loss": valid_metrics["loss"]}
    test_metrics, test_arrays = evaluate_downstream(
        model,
        loaders["test"],
        device,
        str(tcfg["amp"]),
        threshold=selected_threshold,
        task_names=task_names,
        collect_embeddings=True,
    )
    result = {
        "dataset": dataset_name,
        "dataset_display_name": cfg["datasets"][dataset_name]["display_name"],
        "num_tasks": num_tasks,
        "task_names": task_names,
        "model": model_name,
        "initialization": initialization,
        "seed": int(seed),
        "parameters": counts,
        "best_epoch": int(checkpoint["epoch"]),
        "selection_metric": str(tcfg["monitor"]),
        "best_validation_metric": float(checkpoint["best_metric"]),
        "selected_threshold_from_validation": selected_threshold,
        "total_training_seconds_this_invocation": time.time() - training_started,
        "initialization_manifest": initialization_manifest,
        "validation": valid_metrics,
        "test": test_metrics,
        "runtime": manifest,
        "model_config": model_cfg,
        "run_signature": signature,
        "best_checkpoint": str(best_path),
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _save_downstream_predictions(
        run_dir / "valid_predictions.csv", valid_arrays, task_names
    )
    _save_downstream_predictions(
        run_dir / "test_predictions.csv", test_arrays, task_names
    )
    print("[result] " + json.dumps(result, ensure_ascii=False), flush=True)
    return result
