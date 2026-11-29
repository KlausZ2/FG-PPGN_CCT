from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "downstream.json"
PREPARED_ROOT = PROJECT_ROOT / "baseline_comparison" / "artifacts" / "prepared"
SPLIT_TO_ID = {"train": 0, "valid": 1, "test": 2}


def downstream_config() -> Dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def processed_root(dataset_name: str) -> Path:
    cfg = downstream_config()
    return PROJECT_ROOT / cfg["datasets"][dataset_name]["processed_dir"]


class PackedBaselineDataset(Dataset):
    """PyG view over the existing packed data, without rewriting source data.

    The released AttrMasking, MolCLR, and MGSSL checkpoints all use two node
    categories (atomic number and chirality) and two edge categories (bond type
    and bond direction). Bond directions are prepared once from the original
    SMILES and stored below ``baseline_comparison/artifacts``.
    """

    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        self.root = processed_root(dataset_name)
        self.prepared_root = PREPARED_ROOT / dataset_name
        if not (self.prepared_root / "manifest.json").exists():
            raise FileNotFoundError(
                f"Missing prepared baseline data for {dataset_name}; run "
                "python baseline_comparison/prepare_data.py first."
            )

        self.atom_features = np.load(self.root / "atom_features.npy", mmap_mode="r")
        self.node_ptr = np.load(self.root / "node_ptr.npy", mmap_mode="r")
        self.edge_index = np.load(self.root / "edge_index.npy", mmap_mode="r")
        self.edge_type = np.load(self.root / "edge_type.npy", mmap_mode="r")
        self.edge_ptr = np.load(self.root / "edge_ptr.npy", mmap_mode="r")
        self.labels = np.load(self.root / "labels.npy", mmap_mode="r")
        self.split = np.load(self.root / "split.npy", mmap_mode="r")
        self.edge_direction = np.load(
            self.prepared_root / "edge_direction.npy", mmap_mode="r"
        )
        self.eligible = np.load(self.prepared_root / "eligible.npy", mmap_mode="r")
        self.records = pd.read_csv(self.root / "records.csv", usecols=["smiles"])

        self.meta = json.loads((self.root / "meta.json").read_text(encoding="utf-8"))
        dataset_cfg = downstream_config()["datasets"][dataset_name]
        self.task_names = list(
            self.meta.get("task_names")
            or dataset_cfg.get("label_columns")
            or [dataset_cfg["label_column"]]
        )
        self.num_tasks = len(self.task_names)
        if len(self.records) != len(self.labels) or len(self.eligible) != len(self.labels):
            raise RuntimeError(f"Prepared data length mismatch for {dataset_name}")

    def __len__(self) -> int:
        return int(len(self.labels))

    def indices_for_split(self, split_name: str) -> np.ndarray:
        split_id = SPLIT_TO_ID[split_name]
        return np.flatnonzero((self.split == split_id) & self.eligible).astype(np.int64)

    def __getitem__(self, idx: int) -> Data:
        idx = int(idx)
        ns, ne = int(self.node_ptr[idx]), int(self.node_ptr[idx + 1])
        es, ee = int(self.edge_ptr[idx]), int(self.edge_ptr[idx + 1])

        atoms = np.asarray(self.atom_features[ns:ne], dtype=np.int64)
        # Official checkpoint convention: atomic numbers 1..118 map to 0..117.
        x = np.stack((atoms[:, 0] - 1, atoms[:, 1]), axis=1)
        edge_attr = np.stack(
            (
                np.asarray(self.edge_type[es:ee], dtype=np.int64),
                np.asarray(self.edge_direction[es:ee], dtype=np.int64),
            ),
            axis=1,
        )
        label = np.asarray(self.labels[idx], dtype=np.float32).reshape(-1)
        return Data(
            x=torch.from_numpy(x),
            edge_index=torch.from_numpy(
                np.asarray(self.edge_index[:, es:ee], dtype=np.int64)
            ),
            edge_attr=torch.from_numpy(edge_attr),
            y=torch.from_numpy(label),
            # PyG increments attributes whose names contain ``index`` while
            # batching.  ``sample_id`` is graph-level metadata and must remain
            # the original packed-dataset row id.
            sample_id=torch.tensor([idx], dtype=torch.long),
        )
