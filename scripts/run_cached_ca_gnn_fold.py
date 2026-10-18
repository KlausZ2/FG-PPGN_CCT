#!/usr/bin/env python3
"""Train one CA-GNN CV fold from a kernel bundle built by the search runner."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch_geometric.datasets import TUDataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "context_aware_wl"))
import run_context_aware_gnn_search as runner  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True, help="Zero-based CV fold index")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    options = parse_args()
    options.output_dir.mkdir(parents=True, exist_ok=True)
    run_args_path = options.condition_dir / "run_args.json"
    args = SimpleNamespace(**json.loads(run_args_path.read_text(encoding="utf-8")))
    for key in (
        "data_root",
        "runs_dir",
        "svm_runs_dir",
        "best_gnn_config_csv",
        "per_dataset_negative_config",
    ):
        value = getattr(args, key, None)
        if value is not None:
            setattr(args, key, Path(value))

    if len(args.datasets) != 1:
        raise ValueError(f"expected one dataset in {run_args_path}, found {args.datasets}")
    dataset_name = args.datasets[0]
    args = runner.specialize_args_for_dataset(args, dataset_name)
    candidates = runner.select_candidate_configs(dataset_name, args)
    models = runner.resolve_models_for_dataset(args.models, dataset_name)
    if len(candidates) != 1 or len(models) != 1 or len(args.fusions) != 1:
        raise ValueError("cached fold execution requires one candidate, model, and fusion")
    config = candidates[0]
    model_type = models[0]
    fusion = args.fusions[0]
    if fusion in {"ca_learned", "ca_fused_learned"}:
        raise ValueError("parallel cached folds currently require a fixed-affinity fusion")

    npz_paths = list(options.condition_dir.glob("**/wl_context_gnn.npz"))
    if len(npz_paths) != 1:
        raise ValueError(f"expected one cached bundle under {options.condition_dir}, found {len(npz_paths)}")
    npz_path = npz_paths[0]
    with np.load(npz_path) as stored:
        bundle = {key: stored[key] for key in stored.files}
    bundle["kernels"] = [bundle["Knorm_1"], bundle["Knorm_2"]]
    bundle["npz"] = npz_path
    bundle["metadata"] = npz_path.with_suffix(".json")

    dataset = TUDataset(root=str(args.data_root), name=dataset_name)
    gin_mask = set(config.mask) if args.node_label_mask_scope in {"both", "gin"} else set()
    data_list, in_dim, edge_dim = runner.preprocess_data_list(
        dataset,
        bundle["ids"],
        dataset_name=dataset_name,
        model_type=model_type,
        degree_cap=args.degree_cap,
        feature_policy=args.feature_policy,
        node_label_mask=gin_mask,
    )
    train_args = runner.make_train_args(
        args,
        affinity_mode="fixed",
        node_label_mask_name=runner.mask_name(config.mask),
        learn_order_scalars=fusion == "ca_sep",
    )
    train_args.experiment_tag = fusion
    train_args.cv_fold_index = options.fold
    (options.output_dir / "train_args.json").write_text(
        json.dumps(vars(train_args), indent=2, default=str), encoding="utf-8"
    )
    record = runner.train_variant(
        dataset_name=dataset_name,
        data_list=data_list,
        labels=bundle["labels"],
        model_type=model_type,
        in_dim=in_dim,
        edge_dim=edge_dim,
        num_classes=int(dataset.num_classes),
        wl_bundle=bundle,
        use_contrastive=True,
        args=train_args,
        out_dir=options.output_dir,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    record.total_graphs = len(dataset)
    row = runner.result_row(
        record,
        config_rank=1,
        config=config,
        fusion=fusion,
        affinity_mode="fixed",
        source=config.source,
        train_args=train_args,
    )
    (options.output_dir / "record.json").write_text(
        json.dumps(row, indent=2), encoding="utf-8"
    )
    print(f"Completed {dataset_name} fold {options.fold + 1}", flush=True)


if __name__ == "__main__":
    main()
