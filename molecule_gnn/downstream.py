from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from .chem import ATOM_CARDINALITIES, atom_features, directed_bonds, random_walk_structural_encoding
from .config import project_path
from .functional_groups import identify_functional_groups, rule_manifest


_DOWNSTREAM_RWSE_STEPS = 20


def _downstream_worker_init(rwse_steps: int) -> None:
    global _DOWNSTREAM_RWSE_STEPS
    _DOWNSTREAM_RWSE_STEPS = int(rwse_steps)
    RDLogger.DisableLog("rdApp.*")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except ImportError:
        pass


def downstream_task_names(spec: Dict[str, Any]) -> List[str]:
    """Return the configured binary task columns in stable output order."""

    columns = spec.get("label_columns")
    if columns is None:
        columns = [spec["label_column"]]
    names = [str(name) for name in columns]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"Invalid downstream label columns: {names}")
    return names


def _process_downstream_one(
    item: Tuple[int, str, float | np.ndarray]
) -> Dict[str, Any]:
    raw_index, smiles, label = item
    cleaned = str(smiles).strip()
    try:
        mol = Chem.MolFromSmiles(cleaned)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError("RDKit parse failure")
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        atoms = atom_features(mol)
        edge_index, edge_type = directed_bonds(mol)
        group_types, group_members = identify_functional_groups(mol)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(
            mol=mol, includeChirality=False
        )
        return {
            "raw_index": int(raw_index),
            "smiles": canonical,
            "scaffold": scaffold,
            "label": np.asarray(label, dtype=np.float32),
            "atoms": atoms,
            "edge_index": edge_index,
            "edge_type": edge_type,
            "rwse": random_walk_structural_encoding(
                atoms.shape[0], edge_index, _DOWNSTREAM_RWSE_STEPS
            ),
            "group_types": np.asarray(group_types, dtype=np.uint8),
            "group_members": group_members,
        }
    except Exception as exc:
        return {"raw_index": int(raw_index), "error": f"{type(exc).__name__}: {exc}"}


def deepchem_scaffold_split(
    scaffolds: Sequence[str], fractions: Sequence[float] = (0.8, 0.1, 0.1)
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Reproduce DeepChem ScaffoldSplitter ordering and assignment."""

    fractions_arr = np.asarray(fractions, dtype=np.float64)
    if fractions_arr.shape != (3,) or not np.isclose(fractions_arr.sum(), 1.0):
        raise ValueError("fractions must contain train/valid/test and sum to one")
    groups: Dict[str, List[int]] = defaultdict(list)
    for index, scaffold in enumerate(scaffolds):
        groups[str(scaffold)].append(index)
    scaffold_sets = [
        indices
        for _, indices in sorted(
            ((key, sorted(value)) for key, value in groups.items()),
            key=lambda item: (len(item[1]), item[1][0]),
            reverse=True,
        )
    ]
    train_cutoff = fractions_arr[0] * len(scaffolds)
    valid_cutoff = (fractions_arr[0] + fractions_arr[1]) * len(scaffolds)
    partitions: List[List[int]] = [[], [], []]
    for scaffold_set in scaffold_sets:
        if len(partitions[0]) + len(scaffold_set) > train_cutoff:
            if len(partitions[0]) + len(partitions[1]) + len(scaffold_set) > valid_cutoff:
                partitions[2].extend(scaffold_set)
            else:
                partitions[1].extend(scaffold_set)
        else:
            partitions[0].extend(scaffold_set)
    split = np.full(len(scaffolds), -1, dtype=np.int8)
    for split_id, indices in enumerate(partitions):
        split[indices] = split_id
    if np.any(split < 0):
        raise RuntimeError("Scaffold splitter left unassigned records")
    return split, {
        "method": "DeepChem ScaffoldSplitter compatible",
        "fractions": fractions_arr.tolist(),
        "scaffold_count": len(groups),
        "counts": [len(indices) for indices in partitions],
    }


def _ensure_download(path: Path, url: str, expected_md5: str) -> Path:
    if path.exists():
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        if digest != expected_md5:
            raise ValueError(f"MD5 mismatch for {path}: {digest} != {expected_md5}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".download")
    print(f"[download] {url} -> {path}", flush=True)
    urllib.request.urlretrieve(url, temporary)
    digest = hashlib.md5(temporary.read_bytes()).hexdigest()
    if digest != expected_md5:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"Downloaded MD5 mismatch for {path}: {digest}")
    os.replace(temporary, path)
    return path


def _save_array(output_dir: Path, name: str, value: np.ndarray) -> None:
    np.save(output_dir / f"{name}.npy", value, allow_pickle=False)


def preprocess_downstream_dataset(
    cfg: Dict[str, Any], dataset_name: str, workers: int | None = None
) -> Path:
    if dataset_name not in cfg["datasets"]:
        raise ValueError(f"Unknown downstream dataset: {dataset_name}")
    spec = cfg["datasets"][dataset_name]
    output_dir = project_path(cfg, spec["processed_dir"])
    marker = output_dir / "COMPLETE"
    if marker.exists():
        print(f"[downstream-preprocess] already complete: {output_dir}", flush=True)
        return output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite incomplete directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = _ensure_download(
        project_path(cfg, spec["raw_csv"]), spec["url"], spec["md5"]
    )
    task_names = downstream_task_names(spec)
    frame = pd.read_csv(
        raw_path, usecols=[spec["smiles_column"], *task_names]
    )
    frame = frame.dropna(subset=[spec["smiles_column"]]).copy()
    frame[task_names] = frame[task_names].apply(pd.to_numeric, errors="coerce")
    frame = frame.loc[frame[task_names].notna().any(axis=1)]
    items = []
    for index, row in frame.iterrows():
        values = row[task_names].to_numpy(dtype=np.float32)
        label: float | np.ndarray = float(values[0]) if len(task_names) == 1 else values
        items.append((int(index), str(row[spec["smiles_column"]]), label))
    worker_count = max(
        1,
        min(
            int(workers or cfg["preprocessing"]["workers"]),
            os.cpu_count() or 1,
            len(items),
        ),
    )
    started = time.time()
    records: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    print(
        f"[downstream-preprocess] dataset={dataset_name} rows={len(items)} "
        f"workers={worker_count}",
        flush=True,
    )
    with mp.get_context("fork").Pool(
        worker_count,
        initializer=_downstream_worker_init,
        initargs=(int(cfg["preprocessing"]["rwse_steps"]),),
    ) as pool:
        for position, record in enumerate(
            pool.imap(_process_downstream_one, items, chunksize=16), start=1
        ):
            if "error" in record:
                errors.append(record)
            else:
                records.append(record)
            if position % 500 == 0 or position == len(items):
                print(
                    f"[downstream-preprocess] {dataset_name} {position}/{len(items)} "
                    f"invalid={len(errors)}",
                    flush=True,
                )
    if not records:
        raise RuntimeError(f"No valid molecules for {dataset_name}")
    if len(task_names) == 1:
        labels = np.asarray(
            [float(record["label"]) for record in records], dtype=np.float32
        )
    else:
        labels = np.stack([record["label"] for record in records]).astype(np.float32)
    observed_values = labels[np.isfinite(labels)]
    if not set(np.unique(observed_values)).issubset({0.0, 1.0}):
        raise ValueError(
            f"Expected binary or missing labels, got {np.unique(observed_values)}"
        )
    scaffolds = [record["scaffold"] for record in records]
    split, split_meta = deepchem_scaffold_split(
        scaffolds, cfg["preprocessing"]["split"]
    )

    node_ptr, edge_ptr, graph_group_ptr, group_member_ptr = [[0] for _ in range(4)]
    atom_parts: List[np.ndarray] = []
    edge_index_parts: List[np.ndarray] = []
    edge_type_parts: List[np.ndarray] = []
    rwse_parts: List[np.ndarray] = []
    group_type_parts: List[np.ndarray] = []
    group_member_parts: List[np.ndarray] = []
    for record in records:
        atoms, edges = record["atoms"], record["edge_index"]
        atom_parts.append(atoms)
        edge_index_parts.append(edges)
        edge_type_parts.append(record["edge_type"])
        rwse_parts.append(record["rwse"])
        group_type_parts.append(record["group_types"])
        node_ptr.append(node_ptr[-1] + atoms.shape[0])
        edge_ptr.append(edge_ptr[-1] + edges.shape[1])
        graph_group_ptr.append(graph_group_ptr[-1] + len(record["group_types"]))
        for members in record["group_members"]:
            member_array = np.asarray(members, dtype=np.int16)
            group_member_parts.append(member_array)
            group_member_ptr.append(group_member_ptr[-1] + len(member_array))
    total_groups = graph_group_ptr[-1]
    arrays = {
        "atom_features": np.concatenate(atom_parts, axis=0),
        "node_ptr": np.asarray(node_ptr, dtype=np.int64),
        "edge_index": np.concatenate(edge_index_parts, axis=1),
        "edge_type": np.concatenate(edge_type_parts, axis=0),
        "edge_ptr": np.asarray(edge_ptr, dtype=np.int64),
        "rwse": np.concatenate(rwse_parts, axis=0),
        "group_type": np.concatenate(group_type_parts, axis=0)
        if total_groups
        else np.empty((0,), dtype=np.uint8),
        "graph_group_ptr": np.asarray(graph_group_ptr, dtype=np.int64),
        "group_members": np.concatenate(group_member_parts, axis=0)
        if group_member_parts
        else np.empty((0,), dtype=np.int16),
        "group_member_ptr": np.asarray(group_member_ptr, dtype=np.int64),
        "properties": np.zeros((len(records), 3), dtype=np.float32),
        "labels": labels,
        "split": split,
        "raw_index": np.asarray([record["raw_index"] for record in records], dtype=np.int64),
    }
    if arrays["group_member_ptr"].shape[0] != total_groups + 1:
        raise RuntimeError("Functional-group pointers are inconsistent")
    for name, value in arrays.items():
        _save_array(output_dir, name, value)
    split_names = np.asarray(("train", "valid", "test"), dtype=object)
    records_table: Dict[str, Any] = {
        "dataset_index": np.arange(len(records)),
        "raw_index": arrays["raw_index"],
        "smiles": [record["smiles"] for record in records],
        "scaffold": scaffolds,
        "split": split_names[split],
        "num_atoms": np.diff(arrays["node_ptr"]),
        "num_groups": np.diff(arrays["graph_group_ptr"]),
    }
    if len(task_names) == 1:
        records_table["label"] = labels
    else:
        for task_index, task_name in enumerate(task_names):
            records_table[task_name] = labels[:, task_index]
    pd.DataFrame(records_table).to_csv(output_dir / "records.csv", index=False)
    counts = [int(np.sum(split == split_id)) for split_id in range(3)]
    labels_2d = labels[:, None] if labels.ndim == 1 else labels
    labeled_counts = []
    positives = []
    positive_rates = []
    for split_id in range(3):
        split_labels = labels_2d[split == split_id]
        observed = np.isfinite(split_labels)
        split_labeled = observed.sum(axis=0).astype(int)
        split_positives = np.where(observed, split_labels, 0.0).sum(axis=0).astype(int)
        labeled_counts.append(split_labeled.tolist())
        positives.append(split_positives.tolist())
        positive_rates.append(
            np.divide(
                split_positives,
                np.maximum(split_labeled, 1),
                dtype=np.float64,
            ).tolist()
        )
    if len(task_names) == 1:
        labeled_counts = [row[0] for row in labeled_counts]
        positives = [row[0] for row in positives]
        positive_rates = [row[0] for row in positive_rates]
    split_meta.update(
        {
            "labeled_counts": labeled_counts,
            "positive_counts": positives,
            "positive_rates": positive_rates,
        }
    )
    meta = {
        "dataset_name": dataset_name,
        "display_name": spec["display_name"],
        "task": "binary_classification"
        if len(task_names) == 1
        else "multitask_binary_classification",
        "num_tasks": len(task_names),
        "task_names": task_names,
        "num_graphs": len(records),
        "num_invalid": len(errors),
        "num_nodes": int(arrays["atom_features"].shape[0]),
        "num_directed_edges": int(arrays["edge_type"].shape[0]),
        "num_functional_groups": int(total_groups),
        "atom_cardinalities": list(ATOM_CARDINALITIES),
        "rwse_steps": int(cfg["preprocessing"]["rwse_steps"]),
        "split": split_meta,
        "source_url": spec["url"],
        "raw_csv_md5": hashlib.md5(raw_path.read_bytes()).hexdigest(),
        "functional_group_rules": rule_manifest(),
        "preprocessing_seconds": time.time() - started,
        "errors": errors,
    }
    (output_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    marker.write_text("ok\n", encoding="utf-8")
    print(
        f"[downstream-preprocess] complete dataset={dataset_name} "
        f"graphs={len(records)} tasks={len(task_names)} split={counts} ",
        flush=True,
    )
    return output_dir
