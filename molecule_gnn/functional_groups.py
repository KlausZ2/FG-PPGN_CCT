from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

from rdkit import Chem


@dataclass(frozen=True)
class FunctionalGroupRule:
    """A deterministic SMARTS rule whose atom-map numbers identify core atoms."""

    name: str
    smarts: str


# Context atoms are intentionally left unmapped. Only mapped query atoms are
# written back to pair states. The order is part of the experiment definition.
FUNCTIONAL_GROUP_RULES: Tuple[FunctionalGroupRule, ...] = (
    FunctionalGroupRule("carboxylic_acid", "[CX3:1](=[OX1:2])[OX2H1:3]"),
    FunctionalGroupRule("carboxylate", "[CX3:1](=[OX1:2])[O-:3]"),
    FunctionalGroupRule("ester", "[CX3:1](=[OX1:2])[OX2:3][#6]"),
    FunctionalGroupRule("amide", "[NX3:1][CX3:2](=[OX1:3])"),
    FunctionalGroupRule("urea", "[NX3:1][CX3:2](=[OX1:3])[NX3:4]"),
    FunctionalGroupRule("carbamate", "[NX3:1][CX3:2](=[OX1:3])[OX2:4]"),
    FunctionalGroupRule("aldehyde", "[CX3H1:1](=[OX1:2])[#6]"),
    FunctionalGroupRule("ketone", "[#6][CX3:1](=[OX1:2])[#6]"),
    FunctionalGroupRule("alcohol", "[OX2H:1][CX4:2]"),
    FunctionalGroupRule("phenol", "[OX2H:1][c:2]"),
    FunctionalGroupRule("ether", "[OD2:1]([#6:2])[#6:3]"),
    FunctionalGroupRule("primary_amine", "[NX3;H2;!$(N-C=O):1][#6:2]"),
    FunctionalGroupRule("secondary_amine", "[NX3;H1;!$(N-C=O):1]([#6:2])[#6:3]"),
    FunctionalGroupRule("tertiary_amine", "[NX3;H0;!$(N-C=O):1]([#6:2])([#6:3])[#6:4]"),
    FunctionalGroupRule("quaternary_ammonium", "[N+X4:1]"),
    FunctionalGroupRule("imine", "[CX3:1]=[NX2:2]"),
    FunctionalGroupRule("nitrile", "[CX2:1]#[NX1:2]"),
    FunctionalGroupRule("nitro", "[N+X3:1](=[OX1:2])[O-:3]"),
    FunctionalGroupRule("thiol", "[SX2H:1][#6:2]"),
    FunctionalGroupRule("thioether", "[SX2:1]([#6:2])[#6:3]"),
    FunctionalGroupRule("sulfoxide", "[#16X3:1](=[OX1:2])([#6:3])[#6:4]"),
    FunctionalGroupRule("sulfone", "[#16X4:1](=[OX1:2])(=[OX1:3])([#6:4])[#6:5]"),
    FunctionalGroupRule("sulfonamide", "[#16X4:1](=[OX1:2])(=[OX1:3])[NX3:4]"),
    FunctionalGroupRule("phosphate", "[PX4:1](=[OX1:2])([OX2:3])([OX2:4])[OX2:5]"),
    FunctionalGroupRule("alkene", "[CX3:1]=[CX3:2]"),
    FunctionalGroupRule("alkyne", "[CX2:1]#[CX2:2]"),
    FunctionalGroupRule("benzene_ring", "[c:1]1[c:2][c:3][c:4][c:5][c:6]1"),
    FunctionalGroupRule("epoxide", "[OX2r3:1]1[CX4r3:2][CX4r3:3]1"),
    FunctionalGroupRule("lactone", "[OX2r:1][CX3r:2](=[OX1:3])"),
)


def compile_rules(
    rules: Sequence[FunctionalGroupRule] = FUNCTIONAL_GROUP_RULES,
) -> Tuple[Tuple[FunctionalGroupRule, Chem.Mol, Tuple[int, ...]], ...]:
    compiled = []
    for rule in rules:
        query = Chem.MolFromSmarts(rule.smarts)
        if query is None:
            raise ValueError(f"Invalid SMARTS for {rule.name}: {rule.smarts}")
        core_query_indices = tuple(
            atom.GetIdx() for atom in query.GetAtoms() if atom.GetAtomMapNum() > 0
        )
        if not core_query_indices:
            raise ValueError(f"Rule {rule.name} has no mapped core atoms")
        compiled.append((rule, query, core_query_indices))
    return tuple(compiled)


COMPILED_RULES = compile_rules()


def identify_functional_groups(
    mol: Chem.Mol,
) -> Tuple[List[int], List[Tuple[int, ...]]]:
    """Return sorted, de-duplicated (type id, core members) instances."""

    instances = set()
    for type_id, (_, query, core_query_indices) in enumerate(COMPILED_RULES):
        for match in mol.GetSubstructMatches(query, uniquify=True):
            core = tuple(sorted({int(match[qidx]) for qidx in core_query_indices}))
            if core:
                instances.add((type_id, core))
    ordered = sorted(instances, key=lambda item: (item[0], item[1]))
    return [item[0] for item in ordered], [item[1] for item in ordered]


def rule_manifest() -> List[dict]:
    return [
        {"type_id": idx, "name": rule.name, "smarts": rule.smarts}
        for idx, rule in enumerate(FUNCTIONAL_GROUP_RULES)
    ]
