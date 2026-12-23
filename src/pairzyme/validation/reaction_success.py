"""Compare candidate structures with QM/MM reference geometries."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..defaults import DEFAULT_HEAVY_ATOM_RMSD_THRESH_A, DEFAULT_RXN_CENTER_RMSD_THRESH_A
from .qmmm_oracle import (
    BondChange,
    Structure,
    infer_reaction_center,
    parse_pdb,
    parse_residue_id,
    reacting_water_residues,
    select_reactive_block,
)

# Cofactor / ligand atom-name aliases. A QM/MM oracle snapshot and a freshly
# built candidate routinely disagree on cofactor atom names even though the
# atom is chemically identical (e.g. the SAM/SAH transferred-methyl carbon is
# `CE` in the PDB CCD but `CS1` / `CM` in several AMBER/CHARMM QM/MM setups).
# Without normalisation the reaction-centre lookup misses and a *correct*
# structure scores success=False. Keyed by residue-name family; extend as new
# naming variants surface (do not silence — see notes path in evaluate_level1).
_ATOM_NAME_ALIASES: dict[frozenset[str], str] = {
    # SAM / SAH transferred-methyl carbon
    frozenset({"CE", "CS1", "CM"}): "CE",
}


def _canon_name(name: str) -> str:
    """Canonicalise a PDB atom name for cross-source matching.

    Folds the prime / star ribose convention (`C5*` == `C5'`) and applies the
    cofactor alias table. Not residue-scoped: the reactive block keys also
    carry the residue name, so a bare-name collapse cannot cross residues.
    """
    n = name.strip().replace("*", "'")
    for variants, canon in _ATOM_NAME_ALIASES.items():
        if n in variants:
            return canon
    return n


@dataclass
class Level1Result:
    success: bool
    heavy_atom_rmsd_a: float | None
    heavy_atom_rmsd_b: float | None
    reaction_center_distance_errors: list[float]
    bond_changes_used: list[BondChange]
    notes: list[str]
    status: str = "scored"
    reaction_center_pass: bool | None = None
    rmsd_pass: bool | None = None
    extra_heavy_atoms_a: list[str] = field(default_factory=list)
    extra_heavy_atoms_b: list[str] = field(default_factory=list)


def _match_block(
    candidate: Structure, oracle: Structure, block: list[int], residue_map: dict, selected_residues: set,
) -> tuple[dict[int, int], list[str]]:
    """Match by residue identity, or by name when a residue is unique on both sides."""
    selected = {oracle.atoms[i].residue_key for i in block}
    candidate_block = select_reactive_block(
        candidate, reactive_residues={residue_map.get(key, key) for key in selected_residues},
    )

    def by_residue(structure, indices):
        groups = defaultdict(list)
        for i in indices:
            groups[structure.atoms[i].residue_key].append(i)
        return groups

    ref_groups = by_residue(oracle, block)
    cand_groups = by_residue(candidate, candidate_block)
    residue_pairs = {}
    for key in selected:
        target = residue_map.get(key, key)
        if target not in cand_groups:
            continue
        ref_name = oracle.atoms[ref_groups[key][0]].resname
        cand_name = candidate.atoms[cand_groups[target][0]].resname
        if key in residue_map or (target not in residue_map.values() and ref_name == cand_name):
            residue_pairs[key] = target
    remaining_refs = selected - residue_pairs.keys() - residue_map.keys()
    remaining_cands = cand_groups.keys() - set(residue_pairs.values())

    def by_name(structure, groups, keys):
        names = defaultdict(list)
        for key in keys:
            names[structure.atoms[groups[key][0]].resname].append(key)
        return names

    left = by_name(oracle, ref_groups, remaining_refs)
    right = by_name(candidate, cand_groups, remaining_cands)
    for name in left.keys() & right.keys():
        if len(left[name]) == len(right[name]) == 1:
            residue_pairs[left[name][0]] = right[name][0]

    def atom_key(atom):
        return _canon_name(atom.name), atom.element.upper()

    pairs = {}
    for ref_key, cand_key in residue_pairs.items():
        ref_atoms = defaultdict(list)
        cand_atoms = defaultdict(list)
        for i in ref_groups[ref_key]:
            ref_atoms[atom_key(oracle.atoms[i])].append(i)
        for j in cand_groups[cand_key]:
            cand_atoms[atom_key(candidate.atoms[j])].append(j)
        for key in ref_atoms.keys() & cand_atoms.keys():
            if len(ref_atoms[key]) == len(cand_atoms[key]) == 1:
                pairs[ref_atoms[key][0]] = cand_atoms[key][0]

    used = set(pairs.values())
    extra_atoms = (candidate.atoms[j] for j in candidate_block if j not in used)
    extras = [f"{a.residue_id}/{a.name}" for a in extra_atoms]
    return pairs, extras


def _kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    """RMSD of ``p`` onto ``q`` after optimal rigid superposition (Kabsch)."""
    pc = p - p.mean(0)
    qc = q - q.mean(0)
    u, _, vt = np.linalg.svd(pc.T @ qc)
    d = float(np.sign(np.linalg.det(vt.T @ u.T)))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    aligned = pc @ rot.T
    diff = aligned - qc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _heavy_block_rmsd(candidate: Structure, oracle: Structure, pairs: dict[int, int]) -> float | None:
    if not pairs:
        return None
    return _kabsch_rmsd(candidate.coords(list(pairs.values())), oracle.coords(list(pairs)))


def evaluate_level1(
    candidate_a_pdb: Path | str,
    candidate_b_pdb: Path | str,
    oracle_a_pdb: Path | str,
    oracle_b_pdb: Path | str,
    *,
    rxn_center_thresh_a: float = DEFAULT_RXN_CENTER_RMSD_THRESH_A,
    heavy_atom_thresh_a: float = DEFAULT_HEAVY_ATOM_RMSD_THRESH_A,
    reactive_residues: tuple[str, ...] = (),
    residue_map: dict[str, str] | None = None,
) -> Level1Result:
    """Compare both endpoints. Select participating residues by ``CHAIN:RESSEQ``."""
    selected = {parse_residue_id(v) for v in reactive_residues}
    mapping = {parse_residue_id(k): parse_residue_id(v) for k, v in (residue_map or {}).items()}
    if len(mapping) != len(residue_map or {}) or len(mapping) != len(set(mapping.values())):
        raise ValueError("residue_map must give one distinct candidate residue per reference residue")

    cand_a, cand_b, oracle_a, oracle_b = map(
        parse_pdb, (candidate_a_pdb, candidate_b_pdb, oracle_a_pdb, oracle_b_pdb),
    )
    if len(oracle_a.atoms) != len(oracle_b.atoms):
        raise ValueError("reference endpoints must have equal atom counts and preserved atom order")
    for reference, candidate in ((oracle_a, cand_a), (oracle_b, cand_b)):
        ref_keys = {a.residue_key for a in reference.atoms}
        cand_keys = {a.residue_key for a in candidate.atoms}
        if selected - ref_keys:
            raise ValueError("reactive_residues must name an existing CHAIN:RESSEQ in both references")
        if mapping.keys() - ref_keys or set(mapping.values()) - cand_keys:
            raise ValueError("residue_map must use existing CHAIN:RESSEQ identifiers in both endpoints")

    selected.update(reacting_water_residues(oracle_a, oracle_b))
    block_a = select_reactive_block(oracle_a, reactive_residues=selected)
    block_b = select_reactive_block(oracle_b, reactive_residues=selected)
    if not block_a:
        return Level1Result(
            False, None, None, [], [], ["reference has no reactive heavy atoms"],
            status="oracle_no_reactive_block",
        )

    bonds = infer_reaction_center(oracle_a, oracle_b, indices=block_a)
    pairs_a, extra_a = _match_block(cand_a, oracle_a, block_a, mapping, selected)
    pairs_b, extra_b = _match_block(cand_b, oracle_b, block_b, mapping, selected)
    errors = []
    bonds_used = []
    for bond in bonds:
        i, j = bond.atom_i, bond.atom_j
        if i in pairs_a and j in pairs_a and i in pairs_b and j in pairs_b:
            da = np.linalg.norm(cand_a.atoms[pairs_a[i]].coord - cand_a.atoms[pairs_a[j]].coord)
            db = np.linalg.norm(cand_b.atoms[pairs_b[i]].coord - cand_b.atoms[pairs_b[j]].coord)
            errors.extend((float(abs(da - bond.distance_a)), float(abs(db - bond.distance_b))))
            bonds_used.append(bond)

    rmsd_a = _heavy_block_rmsd(cand_a, oracle_a, pairs_a)
    rmsd_b = _heavy_block_rmsd(cand_b, oracle_b, pairs_b)
    missing_a = len(block_a) - len(pairs_a)
    missing_b = len(block_b) - len(pairs_b)
    complete_block = not (missing_a or missing_b or extra_a or extra_b)
    complete_center = len(bonds_used) == len(bonds)
    notes = []
    if not bonds:
        notes.append("no forming or breaking bond detected in the reference")
    if missing_a or missing_b:
        notes.append(f"unmatched reference heavy atoms: A {missing_a}/{len(block_a)}, B {missing_b}/{len(block_b)}")
    if extra_a or extra_b:
        notes.append(f"extra candidate heavy atoms: A {', '.join(extra_a) or 'none'}, B {', '.join(extra_b) or 'none'}")
    if not complete_center:
        notes.append(f"only {len(bonds_used)}/{len(bonds)} reaction-centre bonds matched; unassessed")

    rxn_pass = max(errors) <= rxn_center_thresh_a if complete_center and errors else None
    rmsd_pass = (max(rmsd_a, rmsd_b) <= heavy_atom_thresh_a
                 if complete_block and rmsd_a is not None and rmsd_b is not None else None)
    if not complete_center or not complete_block:
        status = "matching_gap"
    elif not bonds:
        status = "no_reaction_at_endpoints"
    else:
        status = "scored"
    return Level1Result(
        bool(rxn_pass and rmsd_pass), rmsd_a, rmsd_b, errors, bonds_used, notes,
        status=status, reaction_center_pass=rxn_pass, rmsd_pass=rmsd_pass,
        extra_heavy_atoms_a=extra_a, extra_heavy_atoms_b=extra_b,
    )
