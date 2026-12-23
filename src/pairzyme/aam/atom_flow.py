"""Classify the atoms of a mapped reaction by what happens to them.

- stationary: on both sides, with the same bonded neighbours (by map number)
- migrating: on both sides, with other neighbours
- leaving / arriving: with a map number that only the reactant / product side has
- untracked_R / untracked_P: without a map number

An atom that leaves one molecule and arrives in another, such as the methyl group of a
methyltransferase reaction, can have two numbers or none if the molecules were mapped one by one.
:func:`infer_cross_fragment_migration` pairs such atoms by element and isotope.
"""

from __future__ import annotations

import logging
from typing import TypedDict

log = logging.getLogger(__name__)


class AtomFlowEntry(TypedDict, total=False):
    map_num: int
    sym: str
    isotope: int
    side: str           # "R" / "P" / "both"
    nbrs_R: list[int]   # for stationary / migrating
    nbrs_P: list[int]   # for stationary / migrating


class AtomFlow(TypedDict, total=False):
    n_stationary: int
    n_migrating: int
    n_leaving: int
    n_arriving: int
    untracked_R: int
    untracked_P: int
    total_R_heavy: int
    total_P_heavy: int
    migrating: list[AtomFlowEntry]      # detail per migrating atom
    leaving: list[AtomFlowEntry]
    arriving: list[AtomFlowEntry]


def _atoms_by_map_num(mol) -> dict[int, dict]:
    """Return {map_num: {idx, sym, nbrs (sorted map_num tuple)}} for non-H atoms."""
    out: dict[int, dict] = {}
    for a in mol.GetAtoms():
        if a.GetSymbol() == "H":
            continue
        m = a.GetAtomMapNum()
        nbrs = sorted(
            n.GetAtomMapNum() for n in a.GetNeighbors()
            if n.GetSymbol() != "H" and n.GetAtomMapNum() != 0
        )
        out.setdefault(m, {
            "idx": a.GetIdx(),
            "sym": a.GetSymbol(),
            "isotope": a.GetIsotope(),
            "nbrs": tuple(nbrs),
        })
    return out


def classify_atom_flow(mapped_rxn: str) -> AtomFlow:
    """Classify every heavy atom in a mapped reaction SMILES.

    Parameters
    ----------
    mapped_rxn: str
        ``"<R_mapped_smi>>><P_mapped_smi>"`` — AAM-tagged SMILES emitted by
        any of (RXNMapper, SLAPMapper, MCS).

    Returns
    -------
    AtomFlow dict with stationary / migrating / leaving / arriving /
    untracked counts and detailed atom info.
    """
    from rdkit import Chem

    if ">>" not in mapped_rxn:
        raise ValueError(f"mapped_rxn needs '>>' separator: {mapped_rxn!r}")
    r_smi, p_smi = mapped_rxn.split(">>", 1)
    r_mol = Chem.MolFromSmiles(r_smi)
    p_mol = Chem.MolFromSmiles(p_smi)
    if r_mol is None or p_mol is None:
        raise ValueError(f"failed to parse mapped_rxn: {mapped_rxn!r}")

    r_by_map = _atoms_by_map_num(r_mol)
    p_by_map = _atoms_by_map_num(p_mol)

    r_set = set(r_by_map.keys()) - {0}
    p_set = set(p_by_map.keys()) - {0}

    stationary_count = 0
    migrating: list[AtomFlowEntry] = []
    for m in sorted(r_set & p_set):
        r_nbrs = r_by_map[m]["nbrs"]
        p_nbrs = p_by_map[m]["nbrs"]
        if r_nbrs == p_nbrs:
            stationary_count += 1
        else:
            migrating.append({
                "map_num": m,
                "sym": r_by_map[m]["sym"],
                "isotope": r_by_map[m]["isotope"],
                "side": "both",
                "nbrs_R": list(r_nbrs),
                "nbrs_P": list(p_nbrs),
            })

    leaving: list[AtomFlowEntry] = []
    for m in sorted(r_set - p_set):
        leaving.append({
            "map_num": m,
            "sym": r_by_map[m]["sym"],
            "isotope": r_by_map[m]["isotope"],
            "side": "R",
            "nbrs_R": list(r_by_map[m]["nbrs"]),
        })

    arriving: list[AtomFlowEntry] = []
    for m in sorted(p_set - r_set):
        arriving.append({
            "map_num": m,
            "sym": p_by_map[m]["sym"],
            "isotope": p_by_map[m]["isotope"],
            "side": "P",
            "nbrs_P": list(p_by_map[m]["nbrs"]),
        })

    # Collect untracked atoms with full info so element balance can include them
    untracked_R_atoms: list[AtomFlowEntry] = []
    untracked_P_atoms: list[AtomFlowEntry] = []
    for a in r_mol.GetAtoms():
        if a.GetSymbol() == "H" or a.GetAtomMapNum() != 0:
            continue
        untracked_R_atoms.append({
            "map_num": 0, "sym": a.GetSymbol(),
            "isotope": a.GetIsotope(), "side": "R",
            "nbrs_R": sorted(
                n.GetAtomMapNum() for n in a.GetNeighbors() if n.GetAtomMapNum() != 0
            ),
        })
    for a in p_mol.GetAtoms():
        if a.GetSymbol() == "H" or a.GetAtomMapNum() != 0:
            continue
        untracked_P_atoms.append({
            "map_num": 0, "sym": a.GetSymbol(),
            "isotope": a.GetIsotope(), "side": "P",
            "nbrs_P": sorted(
                n.GetAtomMapNum() for n in a.GetNeighbors() if n.GetAtomMapNum() != 0
            ),
        })
    untracked_r = len(untracked_R_atoms)
    untracked_p = len(untracked_P_atoms)

    n_frags_R = len(Chem.GetMolFrags(r_mol))
    n_frags_P = len(Chem.GetMolFrags(p_mol))
    is_multi = (n_frags_R > 1 or n_frags_P > 1)

    result: AtomFlow = {
        "n_stationary": stationary_count,
        "n_migrating": len(migrating),
        "n_leaving": len(leaving),
        "n_arriving": len(arriving),
        "untracked_R": untracked_r,
        "untracked_P": untracked_p,
        "total_R_heavy": r_mol.GetNumHeavyAtoms(),
        "total_P_heavy": p_mol.GetNumHeavyAtoms(),
        "n_fragments_R": n_frags_R,
        "n_fragments_P": n_frags_P,
        "multi_component": is_multi,
        "migrating": migrating,
        "leaving": leaving,
        "arriving": arriving,
    }
    # Atoms without a map number take part in the pairing, too.
    result["untracked_R_atoms"] = untracked_R_atoms
    result["untracked_P_atoms"] = untracked_P_atoms
    cross_pairs = infer_cross_fragment_migration(result)
    result["cross_fragment_migration"] = [
        {"R_atom": r_entry, "P_atom": p_entry}
        for r_entry, p_entry in cross_pairs
    ]
    result["n_cross_fragment_migration"] = len(cross_pairs)
    return result


def infer_cross_fragment_migration(
    flow: AtomFlow,
) -> list[tuple[AtomFlowEntry, AtomFlowEntry]]:
    """Pair the atoms that leave with those that arrive, by element and isotope.

    In SAM + substrate >> SAH + product, the methyl carbon that SAM loses is paired
    with the carbon that the product gains. Returns (reactant atom, product atom)
    pairs; atoms without a counterpart are left out.
    """
    from collections import defaultdict

    by_el_R = defaultdict(list)
    for a in flow.get("leaving", []):
        by_el_R[(a["sym"], a.get("isotope", 0))].append(a)
    # Also include untracked R atoms as candidates for "leaving / migrating"
    for a in flow.get("untracked_R_atoms", []):
        by_el_R[(a["sym"], a.get("isotope", 0))].append(a)
    by_el_P = defaultdict(list)
    for a in flow.get("arriving", []):
        by_el_P[(a["sym"], a.get("isotope", 0))].append(a)
    for a in flow.get("untracked_P_atoms", []):
        by_el_P[(a["sym"], a.get("isotope", 0))].append(a)

    pairs = []
    for el, r_list in by_el_R.items():
        p_list = by_el_P.get(el, [])
        n = min(len(r_list), len(p_list))
        for k in range(n):
            pairs.append((r_list[k], p_list[k]))
    return pairs
