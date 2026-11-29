from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


CHIRALITY = {
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED: 0,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW: 1,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW: 2,
    Chem.rdchem.ChiralType.CHI_OTHER: 3,
}
HYBRIDIZATION = {
    Chem.rdchem.HybridizationType.UNSPECIFIED: 0,
    Chem.rdchem.HybridizationType.S: 1,
    Chem.rdchem.HybridizationType.SP: 2,
    Chem.rdchem.HybridizationType.SP2: 3,
    Chem.rdchem.HybridizationType.SP3: 4,
    Chem.rdchem.HybridizationType.SP3D: 5,
    Chem.rdchem.HybridizationType.SP3D2: 6,
}
BOND_TYPES = {
    Chem.rdchem.BondType.SINGLE: 0,
    Chem.rdchem.BondType.DOUBLE: 1,
    Chem.rdchem.BondType.TRIPLE: 2,
    Chem.rdchem.BondType.AROMATIC: 3,
}

# atomic number, chirality, degree, formal charge, total H, hybridization,
# aromatic, in-ring
ATOM_CARDINALITIES: Tuple[int, ...] = (119, 4, 11, 11, 9, 7, 2, 2)


def atom_features(mol: Chem.Mol) -> np.ndarray:
    rows = []
    for atom in mol.GetAtoms():
        rows.append(
            (
                min(max(atom.GetAtomicNum(), 0), 118),
                CHIRALITY.get(atom.GetChiralTag(), 3),
                min(atom.GetTotalDegree(), 10),
                min(max(atom.GetFormalCharge(), -5), 5) + 5,
                min(atom.GetTotalNumHs(includeNeighbors=True), 8),
                HYBRIDIZATION.get(atom.GetHybridization(), 0),
                int(atom.GetIsAromatic()),
                int(atom.IsInRing()),
            )
        )
    return np.asarray(rows, dtype=np.uint8)


def directed_bonds(mol: Chem.Mol) -> Tuple[np.ndarray, np.ndarray]:
    edges, types = [], []
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bond_type = BOND_TYPES.get(bond.GetBondType())
        if bond_type is None:
            raise ValueError(f"Unsupported bond type {bond.GetBondType()}")
        edges.extend(((begin, end), (end, begin)))
        types.extend((bond_type, bond_type))
    if not edges:
        return np.empty((2, 0), dtype=np.int16), np.empty((0,), dtype=np.uint8)
    return np.asarray(edges, dtype=np.int16).T, np.asarray(types, dtype=np.uint8)


def random_walk_structural_encoding(
    num_nodes: int, edge_index: np.ndarray, steps: int
) -> np.ndarray:
    """Exact diag(P^k), k=1..steps, matching GraphGPS/GNN+ RWSE."""

    adjacency = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    if edge_index.shape[1]:
        adjacency[edge_index[0], edge_index[1]] = 1.0
    degree = adjacency.sum(axis=1)
    transition = np.divide(
        adjacency,
        degree[:, None],
        out=np.zeros_like(adjacency),
        where=degree[:, None] != 0,
    )
    power = transition.copy()
    rwse = np.empty((num_nodes, steps), dtype=np.float32)
    for step in range(steps):
        rwse[:, step] = np.diag(power)
        if step + 1 < steps:
            power = power @ transition
    return rwse.astype(np.float16)


def scaffold_key(mol: Chem.Mol, canonical_smiles: str) -> str:
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    # Grouping all acyclic molecules under an empty scaffold would create one
    # artificial giant group, so use their canonical molecule as the key.
    return scaffold if scaffold else f"ACYCLIC::{canonical_smiles}"
