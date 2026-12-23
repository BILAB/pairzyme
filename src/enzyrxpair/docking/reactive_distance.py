"""Reactive-atom distance computation for variant D (ensemble + reactive-distance).

User 2026-05-12 directive: implement 6+ multi-entity / multi-state variants;
the lit-review subagent (a6868fb7c3df19573) ranked ensemble + reactive-distance
frame selection as REC-1 (cheapest, biggest expected win).

For each AF3 receptor sample, after coupled-dock completes we have
final_candidate_<state>_complex.pdb with a docked ligand on chain X. The AAM
map.json carries bond_changes — atom_map_num pairs whose bond order changes
between R and P. The distance between those atom pairs in the docked complex
is a "near-attack conformation" proxy: small d on forming bonds in R means
the ligand is poised to react.

Used as an alternative score_key element in the receptors_pool loop (cli.py
``_run_build_coupled``). Opt-in via yaml ``coupled.pool_selector: reactive_distance``.

References:
- Korb et al. JCIM 2010 DOI:10.1021/ci900407c (ensemble docking enrichment)
- DINC-ensemble J Mol Biol 2025 (multi-frame reactive-distance pose selection)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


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
    #   (a) canonical (enzyrxpair map): top-level "mapped_rxn" (R>>P SMILES)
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
