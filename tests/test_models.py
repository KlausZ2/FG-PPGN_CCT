from __future__ import annotations

import copy

import numpy as np
import torch
from rdkit import Chem

from molecule_gnn.chem import (
    atom_features,
    directed_bonds,
    random_walk_structural_encoding,
)
from molecule_gnn.config import load_config
from molecule_gnn.dataset import collate_dense, collate_sparse
from molecule_gnn.functional_groups import identify_functional_groups
from molecule_gnn.models import FGPPGN, PPGN, build_model


def molecule_sample(smiles: str) -> dict:
    mol = Chem.MolFromSmiles(smiles)
    atoms = atom_features(mol)
    edges, edge_types = directed_bonds(mol)
    group_types, groups = identify_functional_groups(mol)
    pointers = [0]
    members = []
    for group in groups:
        members.extend(group)
        pointers.append(len(members))
    return {
        "dataset_index": 0,
        "raw_index": 0,
        "atoms": atoms,
        "edge_index": edges,
        "edge_type": edge_types,
        "rwse": random_walk_structural_encoding(len(atoms), edges, 20).astype(np.float32),
        "group_type": np.asarray(group_types, dtype=np.uint8),
        "group_members": np.asarray(members, dtype=np.int16),
        "group_member_ptr": np.asarray(pointers, dtype=np.int64),
        "label": 1.0,
        "properties": np.asarray((1.0, 0.8, 2.0), dtype=np.float32),
    }


def permute_sample(sample: dict, permutation: np.ndarray) -> dict:
    result = copy.deepcopy(sample)
    inverse = np.empty_like(permutation)
    inverse[permutation] = np.arange(len(permutation))
    result["atoms"] = sample["atoms"][permutation]
    result["rwse"] = sample["rwse"][permutation]
    result["edge_index"] = inverse[sample["edge_index"]]
    result["group_members"] = inverse[sample["group_members"]]
    return result


def test_all_models_are_atom_permutation_invariant() -> None:
    torch.manual_seed(7)
    cfg = load_config("configs/experiment.json")
    sample = molecule_sample("CC(=O)NCCc1ccccc1C#N")
    permutation = np.random.default_rng(11).permutation(len(sample["atoms"]))
    permuted = permute_sample(sample, permutation)
    for model_name, model_cfg in cfg["models"].items():
        model = build_model(model_name, model_cfg, 20).eval()
        collate = collate_sparse if model_name == "gin_plus_rwse" else collate_dense
        with torch.no_grad():
            original_output = model(collate([sample]))
            permuted_output = model(collate([permuted]))
        torch.testing.assert_close(original_output, permuted_output, rtol=2e-5, atol=2e-5)


def test_fg_ppgn_reduces_exactly_to_ppgn_when_lambdas_are_zero() -> None:
    torch.manual_seed(17)
    cfg = load_config("configs/experiment.json")
    fg = FGPPGN(cfg["models"]["fg_ppgn"]).eval()
    baseline = PPGN(cfg["models"]["ppgn"]).eval()
    baseline.initializer.load_state_dict(fg.initializer.state_dict())
    baseline.head.load_state_dict(fg.head.state_dict())
    for baseline_layer, fg_layer in zip(baseline.layers, fg.layers):
        baseline_layer.load_state_dict(fg_layer.ppgn.state_dict())
        fg_layer.lambda_group.data.zero_()
    batch = collate_dense([molecule_sample("CC(=O)NCC#N")])
    with torch.no_grad():
        torch.testing.assert_close(fg(batch), baseline(batch), rtol=0.0, atol=0.0)


def test_group_free_molecule_is_supported() -> None:
    cfg = load_config("configs/experiment.json")
    sample = molecule_sample("CCCC")
    assert len(sample["group_type"]) == 0
    output = FGPPGN(cfg["models"]["fg_ppgn"]).eval()(collate_dense([sample]))
    assert output.shape == (1,)
    assert torch.isfinite(output).all()
