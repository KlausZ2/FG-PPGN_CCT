from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from rdkit import Chem

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baseline_comparison.data import PROJECT_ROOT, PREPARED_ROOT, downstream_config, processed_root


BOND_DIRECTIONS = {
    Chem.rdchem.BondDir.NONE: 0,
    Chem.rdchem.BondDir.ENDUPRIGHT: 1,
    Chem.rdchem.BondDir.ENDDOWNRIGHT: 2,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_dataset(dataset_name: str, force: bool = False) -> Dict:
    root = processed_root(dataset_name)
    output = PREPARED_ROOT / dataset_name
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)

    records = pd.read_csv(root / "records.csv")
    atom_features = np.load(root / "atom_features.npy", mmap_mode="r")
    node_ptr = np.load(root / "node_ptr.npy", mmap_mode="r")
    edge_ptr = np.load(root / "edge_ptr.npy", mmap_mode="r")
    edge_type = np.load(root / "edge_type.npy", mmap_mode="r")
    labels = np.load(root / "labels.npy", mmap_mode="r")
    split = np.load(root / "split.npy", mmap_mode="r")
    raw_index = np.load(root / "raw_index.npy", mmap_mode="r")
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    dataset_cfg = downstream_config()["datasets"][dataset_name]
    raw_frame = pd.read_csv(
        PROJECT_ROOT / dataset_cfg["raw_csv"],
        usecols=[dataset_cfg["smiles_column"]],
    )
    task_names = list(
        meta.get("task_names")
        or dataset_cfg.get("label_columns")
        or [dataset_cfg["label_column"]]
    )

    directions = np.zeros(len(edge_type), dtype=np.uint8)
    eligible = np.ones(len(records), dtype=bool)
    reasons = {"over_100_atoms": 0, "unsupported_atom_or_chirality": 0, "parse_or_alignment": 0}

    for idx in range(len(records)):
        # The packed arrays were created before canonical SMILES serialization.
        # Reparse the exact original row so RDKit atom and bond indices align.
        smiles = str(
            raw_frame.loc[int(raw_index[idx]), dataset_cfg["smiles_column"]]
        ).strip()
        ns, ne = int(node_ptr[idx]), int(node_ptr[idx + 1])
        es, ee = int(edge_ptr[idx]), int(edge_ptr[idx + 1])
        atoms = np.asarray(atom_features[ns:ne], dtype=np.int64)
        if ne - ns > 100:
            eligible[idx] = False
            reasons["over_100_atoms"] += 1
        if np.any(atoms[:, 0] < 1) or np.any(atoms[:, 0] > 118) or np.any(atoms[:, 1] > 2):
            eligible[idx] = False
            reasons["unsupported_atom_or_chirality"] += 1

        mol = Chem.MolFromSmiles(smiles)
        if mol is None or 2 * mol.GetNumBonds() != ee - es or mol.GetNumAtoms() != ne - ns:
            eligible[idx] = False
            reasons["parse_or_alignment"] += 1
            continue
        local_dirs = []
        local_types = []
        aligned = True
        for bond in mol.GetBonds():
            direction = BOND_DIRECTIONS.get(bond.GetBondDir())
            if direction is None:
                aligned = False
                break
            bond_type = {
                Chem.rdchem.BondType.SINGLE: 0,
                Chem.rdchem.BondType.DOUBLE: 1,
                Chem.rdchem.BondType.TRIPLE: 2,
                Chem.rdchem.BondType.AROMATIC: 3,
            }.get(bond.GetBondType())
            if bond_type is None:
                aligned = False
                break
            local_dirs.extend((direction, direction))
            local_types.extend((bond_type, bond_type))
        if not aligned or not np.array_equal(
            np.asarray(local_types, dtype=np.uint8), np.asarray(edge_type[es:ee])
        ):
            eligible[idx] = False
            reasons["parse_or_alignment"] += 1
            continue
        directions[es:ee] = np.asarray(local_dirs, dtype=np.uint8)

    np.save(output / "edge_direction.npy", directions)
    np.save(output / "eligible.npy", eligible)

    label_matrix = np.asarray(labels, dtype=np.float32)
    if label_matrix.ndim == 1:
        label_matrix = label_matrix[:, None]
    split_names = {0: "train", 1: "valid", 2: "test"}
    split_counts = {}
    for split_id, split_name in split_names.items():
        indices = np.flatnonzero((split == split_id) & eligible)
        frame = pd.DataFrame({"smiles": records.loc[indices, "smiles"].to_numpy()})
        for task_index, task_name in enumerate(task_names):
            frame[task_name] = label_matrix[indices, task_index]
        frame.to_csv(output / f"{split_name}.csv", index=False, na_rep="")
        np.save(output / f"{split_name}_indices.npy", indices.astype(np.int64))
        split_counts[split_name] = int(len(indices))

    manifest = {
        "dataset": dataset_name,
        "num_original": int(len(records)),
        "num_eligible": int(eligible.sum()),
        "num_removed": int((~eligible).sum()),
        "removal_reasons_not_mutually_exclusive": reasons,
        "split_counts": split_counts,
        "max_atoms": 100,
        "task_names": task_names,
        "edge_direction_nonzero_count": int((directions != 0).sum()),
        "source_records_sha256": sha256(root / "records.csv"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    names = args.datasets or list(downstream_config()["datasets"])
    for name in names:
        result = prepare_dataset(name, force=args.force)
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
