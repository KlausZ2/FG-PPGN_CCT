from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from .chem import (
    ATOM_CARDINALITIES,
    atom_features,
    directed_bonds,
    random_walk_structural_encoding,
    scaffold_key,
)
from .config import canonical_config, project_path
from .functional_groups import identify_functional_groups, rule_manifest


_RWSE_STEPS = 20
ZINC250K_URL = (
    "https://raw.githubusercontent.com/the-matter-lab/chemical_vae/main/"
    "models/zinc/250k_rndm_zinc_drugs_clean_3.csv"
)
ZINC250K_MD5 = "b59078b2b04c6e9431280e3dc42048d5"


def ensure_raw_dataset(raw_path: Path) -> Path:
    """Download the official Chemical VAE CSV if absent and verify its MD5."""

    if raw_path.exists():
        digest = hashlib.md5(raw_path.read_bytes()).hexdigest()
        if digest != ZINC250K_MD5:
            raise ValueError(
                f"Unexpected MD5 for {raw_path}: {digest} (expected {ZINC250K_MD5})"
            )
        return raw_path
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = raw_path.with_suffix(raw_path.suffix + ".download")
    print(f"[download] {ZINC250K_URL} -> {raw_path}", flush=True)
    urllib.request.urlretrieve(ZINC250K_URL, temporary)
    digest = hashlib.md5(temporary.read_bytes()).hexdigest()
    if digest != ZINC250K_MD5:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"Downloaded ZINC-250K MD5 mismatch: {digest}")
    os.replace(temporary, raw_path)
    return raw_path


def _worker_init(rwse_steps: int) -> None:
    global _RWSE_STEPS
    _RWSE_STEPS = rwse_steps
    RDLogger.DisableLog("rdApp.*")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except ImportError:
        pass


def _process_one(item: Tuple[int, str, float, float, float]) -> Dict[str, Any]:
    raw_index, smiles, logp, qed, sas = item
    cleaned = str(smiles).strip()
    mol = Chem.MolFromSmiles(cleaned)
    if mol is None or mol.GetNumAtoms() == 0:
        return {"raw_index": raw_index, "error": "RDKit parse failure"}
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    atoms = atom_features(mol)
    edge_index, edge_type = directed_bonds(mol)
    group_types, group_members = identify_functional_groups(mol)
    return {
        "raw_index": raw_index,
        "smiles": canonical,
        "scaffold": scaffold_key(mol, canonical),
        "properties": np.asarray((logp, qed, sas), dtype=np.float32),
        "atoms": atoms,
        "edge_index": edge_index,
        "edge_type": edge_type,
        "rwse": random_walk_structural_encoding(
            atoms.shape[0], edge_index, _RWSE_STEPS
        ),
        "group_types": np.asarray(group_types, dtype=np.uint8),
        "group_members": group_members,
    }


def _stable_tie_break(value: str, seed: int) -> int:
    digest = hashlib.sha1(f"{seed}:{value}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def scaffold_disjoint_split(
    scaffolds: Sequence[str],
    labels: np.ndarray,
    fractions: Sequence[float],
    seed: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Greedy size/class-balanced assignment of whole scaffold groups."""

    fractions_arr = np.asarray(fractions, dtype=np.float64)
    if fractions_arr.shape != (3,) or not np.isclose(fractions_arr.sum(), 1.0):
        raise ValueError("dataset.split must contain three fractions summing to 1")

    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, scaffold in enumerate(scaffolds):
        groups[scaffold].append(idx)
    ordered = sorted(
        groups.items(),
        key=lambda pair: (-len(pair[1]), _stable_tie_break(pair[0], seed)),
    )

    total = len(scaffolds)
    total_positive = int(labels.sum())
    target_n = fractions_arr * total
    target_pos = fractions_arr * total_positive
    counts = np.zeros(3, dtype=np.int64)
    positives = np.zeros(3, dtype=np.int64)
    split = np.full(total, -1, dtype=np.int8)

    for _, members in ordered:
        group_n = len(members)
        group_pos = int(labels[members].sum())
        scores = []
        for split_id in range(3):
            next_counts = counts.copy()
            next_positive = positives.copy()
            next_counts[split_id] += group_n
            next_positive[split_id] += group_pos
            size_error = np.mean(
                ((next_counts - target_n) / np.maximum(target_n, 1.0)) ** 2
            )
            pos_error = np.mean(
                ((next_positive - target_pos) / np.maximum(target_pos, 1.0)) ** 2
            )
            overflow = np.maximum(next_counts - target_n, 0.0)
            overflow_penalty = 4.0 * np.mean(
                (overflow / np.maximum(target_n, 1.0)) ** 2
            )
            scores.append(size_error + pos_error + overflow_penalty)
        chosen = int(np.argmin(scores))
        split[members] = chosen
        counts[chosen] += group_n
        positives[chosen] += group_pos

    if np.any(split < 0):
        raise RuntimeError("Split assignment left unassigned examples")
    summary = {
        "method": "scaffold_disjoint_greedy_size_class_balance",
        "seed": seed,
        "scaffold_count": len(groups),
        "counts": counts.tolist(),
        "positive_counts": positives.tolist(),
        "positive_rates": (positives / np.maximum(counts, 1)).tolist(),
    }
    return split, summary


def _save_array(output_dir: Path, name: str, value: np.ndarray) -> None:
    np.save(output_dir / f"{name}.npy", value, allow_pickle=False)


def preprocess_dataset(
    cfg: Dict[str, Any], limit: int | None = None, workers: int | None = None
) -> Path:
    dcfg = cfg["dataset"]
    raw_path = ensure_raw_dataset(project_path(cfg, dcfg["raw_csv"]))
    output_dir = project_path(cfg, dcfg["processed_dir"])
    complete_marker = output_dir / "COMPLETE"
    if complete_marker.exists() and limit is None:
        print(f"[preprocess] Complete dataset already exists: {output_dir}", flush=True)
        return output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty incomplete directory: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(raw_path)
    required = ["smiles", "logP", "qed", "SAS"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")
    if limit is not None:
        frame = frame.iloc[:limit].copy()
    items = [
        (int(idx), row.smiles, float(row.logP), float(row.qed), float(row.SAS))
        for idx, row in frame[required].iterrows()
    ]

    worker_count = int(workers or dcfg.get("preprocess_workers", 1))
    worker_count = max(1, min(worker_count, os.cpu_count() or 1))
    started = time.time()
    print(
        f"[preprocess] rows={len(items):,} workers={worker_count} "
        f"rwse_steps={dcfg['rwse_steps']} output={output_dir}",
        flush=True,
    )
    records: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    context = mp.get_context("fork")
    with context.Pool(
        worker_count,
        initializer=_worker_init,
        initargs=(int(dcfg["rwse_steps"]),),
        maxtasksperchild=5000,
    ) as pool:
        iterator = pool.imap(_process_one, items, chunksize=32)
        for position, record in enumerate(iterator, start=1):
            if "error" in record:
                errors.append(record)
            else:
                records.append(record)
            if position % 5000 == 0 or position == len(items):
                rate = position / max(time.time() - started, 1e-6)
                print(
                    f"[preprocess] {position:,}/{len(items):,} "
                    f"({100 * position / len(items):.1f}%) {rate:.1f} mol/s "
                    f"invalid={len(errors)}",
                    flush=True,
                )

    if not records:
        raise RuntimeError("No valid molecules were parsed")

    labels = np.asarray(
        [record["properties"][1] >= float(dcfg["label_threshold"]) for record in records],
        dtype=np.uint8,
    )
    scaffolds = [record["scaffold"] for record in records]
    split, split_summary = scaffold_disjoint_split(
        scaffolds, labels, dcfg["split"], int(dcfg["split_seed"])
    )

    node_ptr, edge_ptr, graph_group_ptr, group_member_ptr = [[0] for _ in range(4)]
    atom_parts: List[np.ndarray] = []
    edge_index_parts: List[np.ndarray] = []
    edge_type_parts: List[np.ndarray] = []
    rwse_parts: List[np.ndarray] = []
    group_type_parts: List[np.ndarray] = []
    group_member_parts: List[np.ndarray] = []
    properties = []
    raw_indices = []

    for record in records:
        atoms = record["atoms"]
        edges = record["edge_index"]
        group_types = record["group_types"]
        atom_parts.append(atoms)
        edge_index_parts.append(edges)
        edge_type_parts.append(record["edge_type"])
        rwse_parts.append(record["rwse"])
        group_type_parts.append(group_types)
        properties.append(record["properties"])
        raw_indices.append(record["raw_index"])
        node_ptr.append(node_ptr[-1] + atoms.shape[0])
        edge_ptr.append(edge_ptr[-1] + edges.shape[1])
        graph_group_ptr.append(graph_group_ptr[-1] + len(group_types))
        for members in record["group_members"]:
            member_array = np.asarray(members, dtype=np.int16)
            group_member_parts.append(member_array)
            group_member_ptr.append(group_member_ptr[-1] + len(member_array))

    total_groups = graph_group_ptr[-1]
    if len(group_member_ptr) != total_groups + 1:
        raise RuntimeError("Functional-group pointer construction is inconsistent")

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
        "properties": np.asarray(properties, dtype=np.float32),
        "labels": labels,
        "split": split,
        "raw_index": np.asarray(raw_indices, dtype=np.int64),
    }
    for name, value in arrays.items():
        _save_array(output_dir, name, value)

    split_names = np.asarray(("train", "valid", "test"), dtype=object)
    metadata_frame = pd.DataFrame(
        {
            "dataset_index": np.arange(len(records), dtype=np.int64),
            "raw_index": raw_indices,
            "smiles": [record["smiles"] for record in records],
            "scaffold": scaffolds,
            "label": labels,
            "split": split_names[split],
            "logP": arrays["properties"][:, 0],
            "qed": arrays["properties"][:, 1],
            "SAS": arrays["properties"][:, 2],
        }
    )
    metadata_frame.to_csv(output_dir / "records.csv", index=False)

    elapsed = time.time() - started
    meta = {
        "dataset_name": "ZINC-250K",
        "task": f"{dcfg['label_property']} >= {dcfg['label_threshold']}",
        "num_graphs": len(records),
        "num_invalid": len(errors),
        "num_nodes": int(arrays["atom_features"].shape[0]),
        "num_directed_edges": int(arrays["edge_type"].shape[0]),
        "num_functional_groups": int(total_groups),
        "atom_cardinalities": list(ATOM_CARDINALITIES),
        "bond_types": ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"],
        "pair_relations": [
            "SELF",
            "NONEDGE",
            "SINGLE",
            "DOUBLE",
            "TRIPLE",
            "AROMATIC",
        ],
        "rwse_steps": int(dcfg["rwse_steps"]),
        "split": split_summary,
        "functional_group_rules": rule_manifest(),
        "raw_csv_md5": hashlib.md5(raw_path.read_bytes()).hexdigest(),
        "preprocessing_seconds": elapsed,
        "config": canonical_config(cfg),
        "errors": errors[:100],
    }
    with (output_dir / "meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)
    complete_marker.write_text("ok\n", encoding="utf-8")
    print(
        f"[preprocess] complete graphs={len(records):,} nodes={meta['num_nodes']:,} "
        f"groups={total_groups:,} elapsed={elapsed / 60:.1f} min",
        flush=True,
    )
    print(f"[preprocess] split={json.dumps(split_summary)}", flush=True)
    return output_dir
