from __future__ import annotations

import contextlib
import csv
import json
import math
import os
import platform
import random
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from .config import canonical_config, project_path
from .dataset import (
    PackedZincDataset,
    PairBudgetBatchSampler,
    collate_dense,
    collate_sparse,
    move_batch,
)
from .metrics import best_f1_threshold, classification_metrics
from .models import build_model, parameter_count


def distributed_context() -> Tuple[int, int, int, bool]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
    return rank, world_size, local_rank, distributed


def seed_everything(seed: int, rank: int) -> None:
    effective_seed = int(seed) + rank
    random.seed(effective_seed)
    np.random.seed(effective_seed)
    torch.manual_seed(effective_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(effective_seed)


def runtime_manifest(
    device: torch.device, rank: int, world_size: int, cfg: Dict[str, Any]
) -> Dict[str, Any]:
    manifest: Dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "rank": rank,
        "world_size": world_size,
        "cpu_count": os.cpu_count(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "num_workers_per_rank": cfg["training"]["num_workers"],
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<all>"),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        manifest["gpu"] = {
            "name": props.name,
            "total_memory_gib": props.total_memory / 2**30,
            "compute_capability": f"{props.major}.{props.minor}",
            "bf16_supported": torch.cuda.is_bf16_supported(),
        }
    return manifest


def _loader_kwargs(training_cfg: Dict[str, Any]) -> Dict[str, Any]:
    workers = int(training_cfg["num_workers"])
    kwargs: Dict[str, Any] = {
        "num_workers": workers,
        "pin_memory": bool(training_cfg["pin_memory"]),
    }
    if workers > 0:
        kwargs["prefetch_factor"] = int(training_cfg["prefetch_factor"])
        kwargs["persistent_workers"] = bool(training_cfg["persistent_workers"])
    return kwargs


def make_loaders(
    cfg: Dict[str, Any], model_name: str, rank: int, world_size: int
) -> Tuple[Dict[str, DataLoader], Dict[str, Any]]:
    root = project_path(cfg, cfg["dataset"]["processed_dir"])
    datasets = {
        split: PackedZincDataset(root, split) for split in ("train", "valid", "test")
    }
    tcfg = cfg["training"]
    mcfg = cfg["models"][model_name]
    kwargs = _loader_kwargs(tcfg)
    loaders: Dict[str, DataLoader] = {}
    samplers: Dict[str, Any] = {}

    if model_name in ("fg_ppgn", "ppgn"):
        for split, dataset in datasets.items():
            sampler = PairBudgetBatchSampler(
                dataset.sizes,
                pair_budget=int(mcfg["pair_token_budget"]),
                bucket_size=int(mcfg["bucket_size"]),
                shuffle=split == "train",
                seed=int(tcfg["seed"]) + {"train": 0, "valid": 1000, "test": 2000}[split],
                rank=rank,
                world_size=world_size,
            )
            samplers[split] = sampler
            loaders[split] = DataLoader(
                dataset, batch_sampler=sampler, collate_fn=collate_dense, **kwargs
            )
    else:
        batch_size = int(mcfg["batch_size"])
        for split, dataset in datasets.items():
            sampler = DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=split == "train",
                seed=int(tcfg["seed"]),
                drop_last=False,
            ) if world_size > 1 else None
            samplers[split] = sampler
            loaders[split] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=split == "train" and sampler is None,
                sampler=sampler,
                drop_last=False,
                collate_fn=collate_sparse,
                **kwargs,
            )
    return loaders, samplers


def _autocast_context(device: torch.device, amp_mode: str):
    if device.type != "cuda" or amp_mode == "off":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if amp_mode == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _all_reduce_pair(total: float, count: int, device: torch.device) -> Tuple[float, int]:
    tensor = torch.tensor((total, count), dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor[0].item()), int(tensor[1].item())


def _gpu_memory_text(device: torch.device) -> str:
    if device.type != "cuda":
        return "cpu"
    allocated = torch.cuda.max_memory_allocated(device) / 2**30
    return f"gpu_peak={allocated:.2f}GiB"


def train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    pos_weight: torch.Tensor,
    amp_mode: str,
    gradient_clip: float,
    rank: int,
    epoch: int,
) -> Dict[str, float]:
    model.train()
    start = time.time()
    running_loss = 0.0
    sample_count = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step, cpu_batch in enumerate(loader, start=1):
        batch = move_batch(cpu_batch, device)
        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device, amp_mode):
            logits = model(batch)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, batch["labels"], pos_weight=pos_weight
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        batch_size = int(batch["labels"].numel())
        running_loss += float(loss.detach().item()) * batch_size
        sample_count += batch_size
        if rank == 0 and (step == 1 or step % 50 == 0 or step == len(loader)):
            elapsed = max(time.time() - start, 1e-6)
            print(
                f"[train] epoch={epoch:03d} step={step:05d}/{len(loader):05d} "
                f"loss={running_loss / sample_count:.5f} "
                f"local_rate={sample_count / elapsed:.1f} mol/s {_gpu_memory_text(device)}",
                flush=True,
            )
    global_loss, global_count = _all_reduce_pair(running_loss, sample_count, device)
    elapsed_tensor = torch.tensor(time.time() - start, dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(elapsed_tensor, op=dist.ReduceOp.MAX)
    elapsed = float(elapsed_tensor.item())
    return {
        "train_loss": global_loss / max(global_count, 1),
        "train_samples": global_count,
        "train_seconds": elapsed,
        "train_molecules_per_second": global_count / max(elapsed, 1e-6),
        "gpu_peak_memory_gib": (
            torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        ),
    }


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_mode: str,
    rank: int,
    threshold: float,
    collect_embeddings: bool = False,
) -> Tuple[Dict[str, Any] | None, Dict[str, np.ndarray] | None]:
    model.eval()
    started = time.time()
    local: Dict[str, List[np.ndarray]] = {
        "dataset_index": [],
        "raw_index": [],
        "labels": [],
        "probabilities": [],
        "properties": [],
    }
    if collect_embeddings:
        local["embeddings"] = []
    loss_sum = 0.0
    count = 0
    for cpu_batch in loader:
        batch = move_batch(cpu_batch, device)
        with _autocast_context(device, amp_mode):
            output = model(batch, return_embedding=collect_embeddings)
            if collect_embeddings:
                logits, embeddings = output
            else:
                logits = output
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, batch["labels"], reduction="sum"
            )
        probabilities = torch.sigmoid(logits.float())
        local["dataset_index"].append(batch["dataset_index"].cpu().numpy())
        local["raw_index"].append(batch["raw_index"].cpu().numpy())
        local["labels"].append(batch["labels"].cpu().numpy())
        local["probabilities"].append(probabilities.cpu().numpy())
        local["properties"].append(batch["properties"].cpu().numpy())
        if collect_embeddings:
            local["embeddings"].append(embeddings.float().cpu().numpy())
        loss_sum += float(loss.item())
        count += int(logits.numel())

    local_arrays = {
        key: np.concatenate(parts, axis=0) for key, parts in local.items()
    }
    payload = {"arrays": local_arrays, "loss_sum": loss_sum, "count": count}
    if dist.is_initialized():
        gathered: List[Dict[str, Any] | None] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, payload)
    else:
        gathered = [payload]
    if rank != 0:
        return None, None

    merged = {
        key: np.concatenate([item["arrays"][key] for item in gathered if item is not None], axis=0)
        for key in local_arrays
    }
    order = np.argsort(merged["dataset_index"], kind="stable")
    merged = {key: value[order] for key, value in merged.items()}
    _, unique_positions = np.unique(merged["dataset_index"], return_index=True)
    merged = {key: value[unique_positions] for key, value in merged.items()}
    total_loss = sum(float(item["loss_sum"]) for item in gathered if item is not None)
    total_count = sum(int(item["count"]) for item in gathered if item is not None)
    metrics = classification_metrics(
        merged["labels"], merged["probabilities"], threshold=threshold
    )
    metrics["loss"] = total_loss / max(total_count, 1)
    metrics["evaluation_seconds"] = time.time() - started
    metrics["molecules_per_second"] = len(merged["labels"]) / max(
        metrics["evaluation_seconds"], 1e-6
    )
    return metrics, merged


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _model_state(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return (model.module if isinstance(model, DistributedDataParallel) else model).state_dict()


def _write_history(path: Path, history: List[Dict[str, Any]]) -> None:
    if not history:
        return
    fields = sorted({key for row in history for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def _save_predictions(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    columns = {
        "dataset_index": arrays["dataset_index"].astype(np.int64),
        "raw_index": arrays["raw_index"].astype(np.int64),
        "label": arrays["labels"].astype(np.int64),
        "probability": arrays["probabilities"].astype(np.float64),
        "logP": arrays["properties"][:, 0],
        "qed": arrays["properties"][:, 1],
        "SAS": arrays["properties"][:, 2],
    }
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns.keys())
        writer.writerows(zip(*columns.values()))
    if "embeddings" in arrays:
        np.save(path.with_name(path.stem + "_embeddings.npy"), arrays["embeddings"])


def run_training(cfg: Dict[str, Any], model_name: str) -> Dict[str, Any] | None:
    rank, world_size, local_rank, distributed = distributed_context()
    tcfg = cfg["training"]
    seed_everything(int(tcfg["seed"]), rank)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    else:
        device = torch.device("cpu")

    output_root = project_path(cfg, tcfg["output_dir"])
    run_dir = output_root / model_name
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = runtime_manifest(device, rank, world_size, cfg)
    model_cfg = cfg["models"][model_name]
    model = build_model(model_name, model_cfg, int(cfg["dataset"]["rwse_steps"]))
    counts = parameter_count(model)
    manifest["model_name"] = model_name
    manifest["model_config"] = model_cfg
    manifest["parameter_count"] = counts
    if rank == 0:
        print("[parallel-config] " + json.dumps(manifest, ensure_ascii=False), flush=True)
        print(
            "[model-config] "
            + json.dumps({"name": model_name, **model_cfg, **counts}, ensure_ascii=False),
            flush=True,
        )
        with (run_dir / "runtime.json").open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)

    model = model.to(device)
    if distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            broadcast_buffers=True,
            find_unused_parameters=False,
        )
    loaders, samplers = make_loaders(cfg, model_name, rank, world_size)
    train_labels = loaders["train"].dataset.labels[loaders["train"].dataset.indices]
    positives = int(np.asarray(train_labels).sum())
    negatives = len(train_labels) - positives
    pos_weight_value = negatives / max(positives, 1) if tcfg["positive_class_weight"] == "auto" else float(tcfg["positive_class_weight"])
    pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32, device=device)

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
    history: List[Dict[str, Any]] = []
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if bool(tcfg["resume"]) and last_path.exists():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        target_model = model.module if isinstance(model, DistributedDataParallel) else model
        target_model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_metric = float(checkpoint["best_metric"])
        patience_used = int(checkpoint.get("patience_used", 0))
        history = checkpoint.get("history", [])
        if rank == 0:
            print(f"[resume] {last_path} -> epoch {start_epoch}", flush=True)

    training_started = time.time()
    for epoch in range(start_epoch, epochs + 1):
        sampler = samplers["train"]
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        train_stats = train_epoch(
            model,
            loaders["train"],
            optimizer,
            device,
            pos_weight,
            str(tcfg["amp"]),
            float(tcfg["gradient_clip"]),
            rank,
            epoch,
        )
        valid_metrics, _ = evaluate(
            model,
            loaders["valid"],
            device,
            str(tcfg["amp"]),
            rank,
            threshold=0.5,
        )
        scheduler.step()
        stop = False
        if rank == 0:
            row = {
                "epoch": epoch,
                "learning_rate": optimizer.param_groups[0]["lr"],
                **train_stats,
                **{f"valid_{key}": value for key, value in valid_metrics.items() if isinstance(value, (int, float))},
            }
            history.append(row)
            monitored = float(valid_metrics[str(tcfg["monitor"])])
            improved = monitored > best_metric + 1e-6
            if improved:
                best_metric = monitored
                patience_used = 0
            else:
                patience_used += 1
            payload = {
                "epoch": epoch,
                "model_name": model_name,
                "model_state": _model_state(model),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_metric": best_metric,
                "patience_used": patience_used,
                "history": history,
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
                f"[epoch] model={model_name} epoch={epoch:03d}/{epochs:03d} "
                f"train_loss={row['train_loss']:.5f} val_loss={row['valid_loss']:.5f} "
                f"val_roc_auc={row['valid_roc_auc']:.5f} val_pr_auc={row['valid_pr_auc']:.5f} "
                f"lr={row['learning_rate']:.2e} improved={improved} patience={patience_used}",
                flush=True,
            )
            stop = (
                epoch >= int(tcfg["min_epochs"])
                and patience_used >= int(tcfg["early_stopping_patience"])
            )
        stop_tensor = torch.tensor(int(stop), device=device)
        if dist.is_initialized():
            dist.broadcast(stop_tensor, src=0)
        if bool(stop_tensor.item()):
            if rank == 0:
                print(f"[early-stop] epoch={epoch} best_{tcfg['monitor']}={best_metric:.6f}", flush=True)
            break

    if dist.is_initialized():
        dist.barrier()
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    target_model = model.module if isinstance(model, DistributedDataParallel) else model
    target_model.load_state_dict(checkpoint["model_state"])
    valid_metrics, valid_arrays = evaluate(
        model,
        loaders["valid"],
        device,
        str(tcfg["amp"]),
        rank,
        threshold=0.5,
        collect_embeddings=False,
    )
    threshold_tensor = torch.tensor(0.5, dtype=torch.float32, device=device)
    if rank == 0:
        threshold_tensor.fill_(
            best_f1_threshold(valid_arrays["labels"], valid_arrays["probabilities"])
        )
    if dist.is_initialized():
        dist.broadcast(threshold_tensor, src=0)
    selected_threshold = float(threshold_tensor.item())
    if rank == 0:
        valid_metrics = classification_metrics(
            valid_arrays["labels"], valid_arrays["probabilities"], selected_threshold
        ) | {"loss": valid_metrics["loss"]}
    test_metrics, test_arrays = evaluate(
        model,
        loaders["test"],
        device,
        str(tcfg["amp"]),
        rank,
        threshold=selected_threshold,
        collect_embeddings=True,
    )

    result = None
    if rank == 0:
        result = {
            "model": model_name,
            "parameters": counts,
            "best_epoch": int(checkpoint["epoch"]),
            "selection_metric": str(tcfg["monitor"]),
            "best_validation_metric": float(checkpoint["best_metric"]),
            "selected_threshold_from_validation": selected_threshold,
            "total_training_seconds_this_invocation": time.time() - training_started,
            "validation": valid_metrics,
            "test": test_metrics,
            "runtime": manifest,
            "model_config": model_cfg,
        }
        with (run_dir / "metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
        _save_predictions(run_dir / "valid_predictions.csv", valid_arrays)
        _save_predictions(run_dir / "test_predictions.csv", test_arrays)
        print("[result] " + json.dumps(result, ensure_ascii=False), flush=True)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return result
