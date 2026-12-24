"""Extract forming / breaking bond pairs from an atom-mapped reaction SMILES.

Atom-mapped SMILES guarantees that every reactant atom carries a 1-based map
number that matches exactly one product atom. Heavy-atom bonds are compared
between the two halves; pairs present in the product but not the reactant are
"forming", and vice-versa for "breaking".
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MappedBondChange:
    map_i: int
    map_j: int
    kind: str  # "forming" or "breaking"


def _atom_neighbors_by_map(mol, ignore_h: bool) -> tuple[dict[int, set[int]], dict[int, str]]:
    """Return ({mapnum: set(neighbor mapnums)}, {mapnum: symbol}) for atoms with a non-zero map number."""
    neighbors: dict[int, set[int]] = {}
    symbols: dict[int, str] = {}
    for atom in mol.GetAtoms():
        m_i = atom.GetAtomMapNum()
        if m_i == 0:
            continue
        if ignore_h and atom.GetSymbol() == "H":
            continue
        symbols[m_i] = atom.GetSymbol()
        nbrs: set[int] = set()
        for nbr in atom.GetNeighbors():
            m_j = nbr.GetAtomMapNum()
            if m_j == 0:
                continue
            if ignore_h and nbr.GetSymbol() == "H":
                continue
            nbrs.add(m_j)
        neighbors[m_i] = nbrs
    return neighbors, symbols


def _read_mapped_smiles(smiles: str, ignore_h: bool):
    from rdkit import Chem

    params = Chem.SmilesParserParams()
    params.removeHs = ignore_h
    return Chem.MolFromSmiles(smiles, params)


def extract_bond_changes(mapped_rxn_smiles: str, *, ignore_h: bool = True) -> list[MappedBondChange]:
    """Diff reactant- and product-side bond sets to produce forming / breaking pairs.

    Heavy-atom default; set ignore_h=False to include hydrogens (proton transfers).
    """
    if ">>" not in mapped_rxn_smiles:
        raise ValueError("expected a reaction SMILES with `>>` separator")
    reactants_smi, products_smi = mapped_rxn_smiles.split(">>", 1)
    # rxnmapper returns "X>Y>Z" form occasionally; we only consume X >> Z.
    if ">" in reactants_smi:
        reactants_smi = reactants_smi.split(">")[0]

    rmol = _read_mapped_smiles(reactants_smi, ignore_h)
    pmol = _read_mapped_smiles(products_smi, ignore_h)
    if rmol is None or pmol is None:
        raise ValueError(f"failed to parse mapped SMILES: {mapped_rxn_smiles!r}")

    r_nbrs, _ = _atom_neighbors_by_map(rmol, ignore_h=ignore_h)
    p_nbrs, _ = _atom_neighbors_by_map(pmol, ignore_h=ignore_h)

    r_bonds: set[tuple[int, int]] = set()
    for m_i, nbrs in r_nbrs.items():
        for m_j in nbrs:
            r_bonds.add((min(m_i, m_j), max(m_i, m_j)))
    p_bonds: set[tuple[int, int]] = set()
    for m_i, nbrs in p_nbrs.items():
        for m_j in nbrs:
            p_bonds.add((min(m_i, m_j), max(m_i, m_j)))

    forming = sorted(p_bonds - r_bonds)
    breaking = sorted(r_bonds - p_bonds)
    out: list[MappedBondChange] = []
    for i, j in forming:
        out.append(MappedBondChange(i, j, "forming"))
    for i, j in breaking:
        out.append(MappedBondChange(i, j, "breaking"))
    return out
