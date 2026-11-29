from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


SPLIT_IDS = {"train": 0, "valid": 1, "test": 2}


class PackedZincDataset(Dataset):
    """Memory-mapped, compact molecular graph dataset."""

    ARRAY_NAMES = (
        "atom_features",
        "node_ptr",
        "edge_index",
        "edge_type",
        "edge_ptr",
        "rwse",
        "group_type",
        "graph_group_ptr",
        "group_members",
        "group_member_ptr",
        "properties",
        "labels",
        "split",
        "raw_index",
    )

    def __init__(self, root: str | Path, split: str | None = None):
        self.root = Path(root)
        if not (self.root / "COMPLETE").exists():
            raise FileNotFoundError(f"Incomplete processed dataset: {self.root}")
        with (self.root / "meta.json").open("r", encoding="utf-8") as handle:
            self.meta = json.load(handle)
        for name in self.ARRAY_NAMES:
            setattr(self, name, np.load(self.root / f"{name}.npy", mmap_mode="r"))
        if split is None:
            self.indices = np.arange(len(self.labels), dtype=np.int64)
        else:
            if split not in SPLIT_IDS:
                raise ValueError(f"Unknown split: {split}")
            self.indices = np.flatnonzero(self.split == SPLIT_IDS[split]).astype(np.int64)
        self.split_name = split

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def graph_num_nodes(self, local_index: int) -> int:
        idx = int(self.indices[local_index])
        return int(self.node_ptr[idx + 1] - self.node_ptr[idx])

    @property
    def sizes(self) -> np.ndarray:
        starts = self.node_ptr[self.indices]
        ends = self.node_ptr[self.indices + 1]
        return np.asarray(ends - starts)

    def __getitem__(self, local_index: int) -> Dict[str, np.ndarray | int | float]:
        idx = int(self.indices[local_index])
        ns, ne = int(self.node_ptr[idx]), int(self.node_ptr[idx + 1])
        es, ee = int(self.edge_ptr[idx]), int(self.edge_ptr[idx + 1])
        gs, ge = int(self.graph_group_ptr[idx]), int(self.graph_group_ptr[idx + 1])
        member_start = int(self.group_member_ptr[gs])
        member_end = int(self.group_member_ptr[ge])
        local_member_ptr = np.asarray(
            self.group_member_ptr[gs : ge + 1] - member_start, dtype=np.int64
        )
        label = np.asarray(self.labels[idx], dtype=np.float32)
        return {
            "dataset_index": idx,
            "raw_index": int(self.raw_index[idx]),
            "atoms": np.asarray(self.atom_features[ns:ne]),
            "edge_index": np.asarray(self.edge_index[:, es:ee]),
            "edge_type": np.asarray(self.edge_type[es:ee]),
            "rwse": np.asarray(self.rwse[ns:ne], dtype=np.float32),
            "group_type": np.asarray(self.group_type[gs:ge]),
            "group_members": np.asarray(self.group_members[member_start:member_end]),
            "group_member_ptr": local_member_ptr,
            "label": float(label) if label.ndim == 0 else label,
            "properties": np.asarray(self.properties[idx]),
        }


class PairBudgetBatchSampler(Sampler[List[int]]):
    """Size-bucketed distributed batches bounded by padded B*N^2 tokens."""

    def __init__(
        self,
        sizes: np.ndarray,
        pair_budget: int,
        bucket_size: int,
        shuffle: bool,
        seed: int,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.sizes = np.asarray(sizes, dtype=np.int64)
        self.pair_budget = int(pair_budget)
        self.bucket_size = int(bucket_size)
        self.shuffle = shuffle
        self.seed = int(seed)
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _all_batches(self) -> List[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        # Global size sorting is important: random chunks followed by an
        # in-chunk sort still mix tiny and large molecules and waste N^2 padding.
        order = sorted(range(len(self.sizes)), key=lambda idx: int(self.sizes[idx]))
        buckets = [order[i : i + self.bucket_size] for i in range(0, len(order), self.bucket_size)]
        if self.shuffle:
            for bucket in buckets:
                rng.shuffle(bucket)
            rng.shuffle(buckets)

        batches: List[List[int]] = []
        for bucket in buckets:
            current: List[int] = []
            max_nodes = 0
            for idx in bucket:
                next_max = max(max_nodes, int(self.sizes[idx]))
                projected = (len(current) + 1) * next_max * next_max
                if current and projected > self.pair_budget:
                    batches.append(current)
                    current = []
                    max_nodes = 0
                current.append(idx)
                max_nodes = max(max_nodes, int(self.sizes[idx]))
            if current:
                batches.append(current)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self) -> Iterator[List[int]]:
        batches = self._all_batches()
        if len(batches) % self.world_size:
            needed = self.world_size - len(batches) % self.world_size
            batches.extend(batches[:needed])
        yield from batches[self.rank :: self.world_size]

    def __len__(self) -> int:
        return math.ceil(len(self._all_batches()) / self.world_size)


def collate_dense(samples: Sequence[Dict]) -> Dict[str, torch.Tensor]:
    batch_size = len(samples)
    max_nodes = max(sample["atoms"].shape[0] for sample in samples)
    feature_count = samples[0]["atoms"].shape[1]
    atoms = torch.zeros((batch_size, max_nodes, feature_count), dtype=torch.long)
    node_mask = torch.zeros((batch_size, max_nodes), dtype=torch.bool)
    relation = torch.ones((batch_size, max_nodes, max_nodes), dtype=torch.long)
    label_shape = np.asarray(samples[0]["label"]).shape
    labels = torch.empty((batch_size, *label_shape), dtype=torch.float32)
    dataset_indices = torch.empty(batch_size, dtype=torch.long)
    raw_indices = torch.empty(batch_size, dtype=torch.long)
    properties = torch.empty((batch_size, 3), dtype=torch.float32)

    group_batch: List[int] = []
    group_slot: List[int] = []
    group_type: List[int] = []
    group_size: List[int] = []
    pair_flat: List[int] = []
    pair_group: List[int] = []
    max_groups = 0

    for batch_id, sample in enumerate(samples):
        num_nodes = sample["atoms"].shape[0]
        atoms[batch_id, :num_nodes] = torch.from_numpy(sample["atoms"].astype(np.int64))
        node_mask[batch_id, :num_nodes] = True
        relation[batch_id, torch.arange(num_nodes), torch.arange(num_nodes)] = 0
        edge_index = sample["edge_index"].astype(np.int64)
        if edge_index.shape[1]:
            relation[
                batch_id,
                torch.from_numpy(edge_index[0]),
                torch.from_numpy(edge_index[1]),
            ] = torch.from_numpy(sample["edge_type"].astype(np.int64)) + 2
        labels[batch_id] = torch.from_numpy(
            np.array(sample["label"], dtype=np.float32, copy=True)
        )
        dataset_indices[batch_id] = sample["dataset_index"]
        raw_indices[batch_id] = sample["raw_index"]
        properties[batch_id] = torch.from_numpy(sample["properties"].astype(np.float32))

        num_groups = len(sample["group_type"])
        max_groups = max(max_groups, num_groups)
        member_ptr = sample["group_member_ptr"]
        members_all = sample["group_members"]
        for local_group in range(num_groups):
            global_group = len(group_batch)
            start, end = int(member_ptr[local_group]), int(member_ptr[local_group + 1])
            members = members_all[start:end].astype(np.int64)
            group_batch.append(batch_id)
            group_slot.append(local_group)
            group_type.append(int(sample["group_type"][local_group]))
            group_size.append(len(members))
            for source in members:
                for target in members:
                    pair_flat.append((batch_id * max_nodes + int(source)) * max_nodes + int(target))
                    pair_group.append(global_group)

    return {
        "atoms": atoms,
        "node_mask": node_mask,
        "relation": relation,
        "labels": labels,
        "dataset_index": dataset_indices,
        "raw_index": raw_indices,
        "properties": properties,
        "group_batch": torch.tensor(group_batch, dtype=torch.long),
        "group_slot": torch.tensor(group_slot, dtype=torch.long),
        "group_type": torch.tensor(group_type, dtype=torch.long),
        "group_size": torch.tensor(group_size, dtype=torch.float32),
        "group_pair_flat": torch.tensor(pair_flat, dtype=torch.long),
        "group_pair_group": torch.tensor(pair_group, dtype=torch.long),
        "max_groups": torch.tensor(max(max_groups, 1), dtype=torch.long),
    }


def collate_sparse(samples: Sequence[Dict]) -> Dict[str, torch.Tensor]:
    atom_parts, rwse_parts, edge_parts, edge_type_parts, batch_parts = [], [], [], [], []
    labels, dataset_indices, raw_indices, properties = [], [], [], []
    offset = 0
    for batch_id, sample in enumerate(samples):
        num_nodes = sample["atoms"].shape[0]
        atom_parts.append(torch.from_numpy(sample["atoms"].astype(np.int64)))
        rwse_parts.append(torch.from_numpy(sample["rwse"].astype(np.float32)))
        edge_parts.append(torch.from_numpy(sample["edge_index"].astype(np.int64)) + offset)
        edge_type_parts.append(torch.from_numpy(sample["edge_type"].astype(np.int64)))
        batch_parts.append(torch.full((num_nodes,), batch_id, dtype=torch.long))
        labels.append(sample["label"])
        dataset_indices.append(sample["dataset_index"])
        raw_indices.append(sample["raw_index"])
        properties.append(sample["properties"])
        offset += num_nodes
    return {
        "atoms": torch.cat(atom_parts, dim=0),
        "rwse": torch.cat(rwse_parts, dim=0),
        "edge_index": torch.cat(edge_parts, dim=1),
        "edge_type": torch.cat(edge_type_parts, dim=0),
        "batch": torch.cat(batch_parts, dim=0),
        "num_graphs": torch.tensor(len(samples), dtype=torch.long),
        "labels": torch.as_tensor(np.asarray(labels, dtype=np.float32)),
        "dataset_index": torch.tensor(dataset_indices, dtype=torch.long),
        "raw_index": torch.tensor(raw_indices, dtype=torch.long),
        "properties": torch.from_numpy(np.asarray(properties, dtype=np.float32)),
    }


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


# The packed representation is dataset-agnostic; retain the original name for
# checkpoint compatibility and expose the clearer alias for downstream tasks.
PackedMoleculeDataset = PackedZincDataset
