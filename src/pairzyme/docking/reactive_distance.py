"""Distances of the atoms whose bonds form or break, in a docked complex.

``coupled.pose_selector: reactive_distance`` ranks the poses of one receptor by them,
``coupled.pool_selector: reactive_distance`` the receptors of a pool.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def receptor_atom(pdb_path: Path, resname: str, atom_name: str, residue: str | int | None = None,
                  what: str = "atom") -> tuple[str, np.ndarray]:
    """The one atom ``resname``/``atom_name`` of a structure: (residue columns 18-27, position).

    ``residue`` is CHAIN:RESSEQ (with an insertion code, if any) or a residue
    number. Several matches are an error that lists them: the first of two
    subunits is not the one that was meant more often than by chance.
    """
    from ..validation.qmmm_oracle import parse_residue_id

    found = {}
    for ln in Path(pdb_path).read_text().splitlines():
        if not ln.startswith(("ATOM  ", "HETATM")) or ln[17:20].strip().upper() != resname.strip().upper() \
                or ln[12:16].strip().upper() != atom_name.strip().upper():
            continue
        place = f"{ln[21:22].strip()}:{ln[22:27].replace(' ', '')}"
        if residue is not None:
            if ":" in str(residue):
                chain, number, icode = parse_residue_id(str(residue))
                if place != f"{chain}:{number}{icode}":
                    continue
            elif ln[22:27].replace(" ", "") != str(residue):
                continue
        found.setdefault(ln[17:27], (place, np.array([float(ln[k:k + 8]) for k in (30, 38, 46)])))
    if len(found) != 1:
        where = f" in residue {residue}" if residue is not None else ""
        raise ValueError(f"{what} {resname}/{atom_name}{where} is " + (
            f"not in {Path(pdb_path).name}" if not found else
            f"in several residues ({', '.join(p for p, _ in found.values())}); name one as CHAIN:RESSEQ"))
    key, (_, xyz) = next(iter(found.items()))
    return key, xyz


def _positions_by_atom(pdb_path: Path, mol, ligand_chain: str) -> dict[int, np.ndarray]:
    """{atom index in ``mol``: position} for the docked ligand on ``ligand_chain``.

    The ligand is matched to the molecules of the mapped SMILES by its
    structure: the atom order of the PDB is that of the SDF, which need not be
    the order of the SMILES. Recorded bond orders and charges (CONECT, column
    79) are used, so that C=O and C-O(-) are told apart; without them the atoms
    are matched by distances.
    """
    from rdkit import Chem

    from ..pose_select import BondAssignError, match_smiles
    from ..validation.structure_check import _filter_by_chain, _load_mol_from_pdb

    whole = _load_mol_from_pdb(Path(pdb_path), proximityBonding=False)
    ligand = _filter_by_chain(whole, ligand_chain)
    if ligand is None:
        return {}
    xyz = np.array(ligand.GetConformer().GetPositions())
    heavy = [a.GetIdx() for a in ligand.GetAtoms() if a.GetAtomicNum() > 1]
    recorded = None
    if ligand.GetNumBonds():
        recorded = Chem.Mol(ligand)
        try:
            Chem.SanitizeMol(recorded)
        except (ValueError, RuntimeError):
            recorded = None
    indices = Chem.GetMolFrags(mol)
    for idx, frag in zip(indices, Chem.GetMolFrags(mol, asMols=True)):
        if frag.GetNumAtoms() != len(heavy):
            continue
        match = recorded.GetSubstructMatch(frag) if recorded is not None else ()
        if match:
            return {idx[k]: xyz[i] for k, i in enumerate(match)}
        try:
            _, order = match_smiles([ligand.GetAtomWithIdx(i).GetSymbol() for i in heavy], xyz[heavy], frag)
        except BondAssignError:
            continue
        return {idx[k]: xyz[heavy[i]] for k, i in enumerate(order)}
    return {}


def compute_reactive_distance(
    complex_pdb: Path,
    map_json_path: Path,
    side: str,
    *,
    ligand_chain: str = "X",
    include_breaking: bool = True,
    include_forming: bool = True,
) -> dict[str, float]:
    """Return reactive-atom distances for the docked ligand in ``complex_pdb``.

    Parameters
    ----------
    complex_pdb
        Path to ``final_candidate_<state>_complex.pdb`` from coupled-dock.
    map_json_path
        Path to the AAM map.json (mapped_smiles + bond_changes).
    side
        ``"R"`` or ``"P"`` — which side of the reaction this complex
        represents. The bond_changes are interpreted as atom_idx in
        ``mapped_smiles[side]``.
    ligand_chain
        Chain ID of the docked ligand (default ``"X"``).
    include_breaking, include_forming
        Whether to include breaking (old > new) and forming (new > old)
        bond pairs. Both default True.

    Returns
    -------
    dict
        ``{"n_pairs": int, "mean": float, "min": float, "max": float,
        "sum": float, "per_pair": list[float]}``. All distances in Å.
        Returns ``n_pairs=0`` and ``nan`` if no pairs are findable.
    """
    from rdkit import Chem

    from ..aam.mapping import atom_map_to_idx

    data = json.loads(Path(map_json_path).read_text())
    bond_changes = data.get("bond_changes")
    # Two schemas in the wild:
    #   (a) canonical (pairzyme map): top-level "mapped_rxn" (R>>P SMILES)
    #       and bond_changes = [{map_i, map_j, kind: "forming"|"breaking"}]
    #   (b) legacy: top-level "mapped_smiles": {"R": smi, "P": smi},
    #       no bond_changes — derive on the fly via extract_bond_changes.
    mapped_smiles_block = data.get("mapped_smiles", {})
    if not bond_changes and mapped_smiles_block:
        # Derive bond_changes from R/P mapped_smiles using AAM diff
        from ..aam.bond_changes import extract_bond_changes
        r_smi = mapped_smiles_block.get("R", "")
        p_smi = mapped_smiles_block.get("P", "")
        if r_smi and p_smi:
            try:
                bcs = extract_bond_changes(f"{r_smi}>>{p_smi}")
                bond_changes = [
                    {"map_i": b.map_i, "map_j": b.map_j, "kind": b.kind}
                    for b in bcs
                ]
            except Exception:
                bond_changes = []
    if not bond_changes:
        bond_changes = []
    smi = mapped_smiles_block.get(side)
    if smi is None:
        mapped_rxn = data.get("mapped_rxn", "")
        if ">>" in mapped_rxn:
            r_smi, p_smi = mapped_rxn.split(">>", 1)
            # Handle X>Y>Z reagent split — keep first half for R
            if ">" in r_smi:
                r_smi = r_smi.split(">")[0]
            if ">" in p_smi:
                p_smi = p_smi.split(">")[-1]
            smi = r_smi if side == "R" else p_smi
    if smi is None or not bond_changes:
        return {"n_pairs": 0, "mean": float("nan"), "min": float("nan"),
                "max": float("nan"), "sum": float("nan"), "per_pair": []}

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return {"n_pairs": 0, "mean": float("nan"), "min": float("nan"),
                "max": float("nan"), "sum": float("nan"), "per_pair": []}

    map_to_idx = atom_map_to_idx(mol)
    pairs: list[tuple[int, int]] = []
    for bc in bond_changes:
        # Schema (a) uses kind, schema (b) might use old/new
        kind = bc.get("kind")
        if kind:
            is_forming = kind == "forming"
            is_breaking = kind == "breaking"
        else:
            old_b = float(bc.get("old", bc.get("old_bond", 0)))
            new_b = float(bc.get("new", bc.get("new_bond", 0)))
            is_forming = new_b > old_b
            is_breaking = old_b > new_b
        if is_forming and not include_forming:
            continue
        if is_breaking and not include_breaking:
            continue
        ia = map_to_idx.get(int(bc.get("map_i", bc.get("i", -1))))
        ib = map_to_idx.get(int(bc.get("map_j", bc.get("j", -1))))
        if ia is None or ib is None:
            continue
        pairs.append((ia, ib))

    if not pairs:
        return {"n_pairs": 0, "mean": float("nan"), "min": float("nan"),
                "max": float("nan"), "sum": float("nan"), "per_pair": []}

    position = _positions_by_atom(complex_pdb, mol, ligand_chain)
    per_pair = [float(np.linalg.norm(position[ia] - position[ib])) for ia, ib in pairs
                if ia in position and ib in position]

    if not per_pair:
        return {"n_pairs": 0, "mean": float("nan"), "min": float("nan"),
                "max": float("nan"), "sum": float("nan"), "per_pair": []}

    return {
        "n_pairs": len(per_pair),
        "mean": sum(per_pair) / len(per_pair),
        "min": min(per_pair),
        "max": max(per_pair),
        "sum": sum(per_pair),
        "per_pair": per_pair,
    }


def reactive_distance_score(
    sub_out_dir: Path,
    map_json_path: Path,
    states: list[str],
    *,
    ligand_chain: str = "X",
) -> float:
    """One-number reactive-distance score for a pool sample.

    Sum of mean reactive-distance over all states. Lower is better. NaN if
    any state lacks a complex PDB or no reactive pairs were findable.

    Note: forming-bond pairs in R should be SMALL (= near-attack) and
    breaking-bond pairs in P should be SMALL (= just-formed product). For
    simplicity we sum both states without per-state weighting; the user can
    override by reading per_pair from compute_reactive_distance directly.
    """
    total = 0.0
    n_states = 0
    for state in states:
        complex_pdb = sub_out_dir / f"final_candidate_{state}_complex.pdb"
        if not complex_pdb.exists():
            return float("nan")
        result = compute_reactive_distance(
            complex_pdb, map_json_path, state, ligand_chain=ligand_chain
        )
        if result["n_pairs"] == 0 or math.isnan(result["mean"]):
            return float("nan")
        total += float(result["mean"])
        n_states += 1
    if n_states == 0:
        return float("nan")
    return total
