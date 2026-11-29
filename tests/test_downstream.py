from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from molecule_gnn.dataset import collate_dense, collate_sparse
from molecule_gnn.downstream import deepchem_scaffold_split
from molecule_gnn.downstream_training import initialize_model
from molecule_gnn.metrics import best_f1_thresholds, multitask_classification_metrics
from molecule_gnn.models import build_model


def test_deepchem_scaffold_split_keeps_scaffolds_disjoint() -> None:
    scaffolds = ["A"] * 4 + ["B"] * 3 + ["C"] * 2 + ["D"]
    split, meta = deepchem_scaffold_split(scaffolds, (0.6, 0.2, 0.2))
    assert meta["counts"] == [6, 3, 1]
    assert np.array_equal(split, np.asarray([0] * 4 + [1] * 3 + [0] * 2 + [2]))
    for scaffold in set(scaffolds):
        indices = [index for index, value in enumerate(scaffolds) if value == scaffold]
        assert len(set(split[indices].tolist())) == 1


def test_pretrained_initialization_loads_backbone_but_not_head(tmp_path: Path) -> None:
    model_cfg = {
        "pair_dim": 8,
        "message_dim": 4,
        "pair_layers": 1,
        "pair_mlp_depth": 2,
        "dropout": 0.1,
    }
    source = build_model("ppgn", model_cfg, 20)
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.fill_(0.125)
    checkpoint_path = tmp_path / "pretrained.pt"
    torch.save({"epoch": 7, "model_state": source.state_dict()}, checkpoint_path)

    torch.manual_seed(123)
    target = build_model("ppgn", model_cfg, 20, num_tasks=2)
    head_before = {
        key: value.clone()
        for key, value in target.state_dict().items()
        if key.startswith("head.")
    }
    cfg = {
        "_project_root": str(tmp_path),
        "pretrained_checkpoints": {"ppgn": str(checkpoint_path)},
    }
    manifest = initialize_model(target, cfg, "ppgn", "pretrained")
    state = target.state_dict()

    assert manifest["source_epoch"] == 7
    assert manifest["loaded_backbone_tensor_count"] > 0
    for key, value in state.items():
        if key.startswith("head."):
            assert torch.equal(value, head_before[key])
        elif value.is_floating_point():
            assert torch.all(value == 0.125)


def test_multitask_metrics_mask_missing_labels() -> None:
    labels = np.asarray(
        [[0.0, 1.0], [1.0, np.nan], [0.0, 0.0], [1.0, 1.0]],
        dtype=np.float32,
    )
    probabilities = np.asarray(
        [[0.1, 0.8], [0.9, 0.2], [0.2, 0.3], [0.8, 0.7]],
        dtype=np.float32,
    )
    thresholds = best_f1_thresholds(labels, probabilities)
    metrics = multitask_classification_metrics(
        labels, probabilities, thresholds, task_names=("a", "b")
    )
    assert isinstance(thresholds, list) and len(thresholds) == 2
    assert metrics["num_tasks"] == 2
    assert metrics["n"] == 7
    assert metrics["valid_roc_auc_tasks"] == 2
    assert metrics["roc_auc"] == 1.0
    assert len(metrics["task_metrics"]) == 2


def test_collators_preserve_multitask_label_shape() -> None:
    samples = []
    for index, label in enumerate(((1.0, np.nan), (0.0, 1.0))):
        samples.append(
            {
                "dataset_index": index,
                "raw_index": index + 10,
                "atoms": np.zeros((1, 8), dtype=np.uint8),
                "edge_index": np.empty((2, 0), dtype=np.int64),
                "edge_type": np.empty((0,), dtype=np.uint8),
                "rwse": np.zeros((1, 20), dtype=np.float32),
                "group_type": np.empty((0,), dtype=np.uint8),
                "group_members": np.empty((0,), dtype=np.int16),
                "group_member_ptr": np.asarray([0], dtype=np.int64),
                "label": np.asarray(label, dtype=np.float32),
                "properties": np.zeros(3, dtype=np.float32),
            }
        )
    assert tuple(collate_dense(samples)["labels"].shape) == (2, 2)
    assert tuple(collate_sparse(samples)["labels"].shape) == (2, 2)
