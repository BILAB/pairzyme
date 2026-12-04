"""Level 1 reaction-center success metric.

Compares an EnzyRxPair candidate (state_a_pdb, state_b_pdb) against the QM/MM
oracle (oracle_a_pdb, oracle_b_pdb) for one elementary edge. Atom ordering is
assumed shared *within* each pair (candidate vs oracle may differ); the
forming / breaking bond pairs are inferred from the oracle and looked up in
the candidate by atom name + resname + resseq.

This is the first measuring stick: scoring / docking / AF3 modules can plug
in here to verify that their output reproduces the oracle reaction-center
geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..defaults import DEFAULT_HEAVY_ATOM_RMSD_THRESH_A, DEFAULT_RXN_CENTER_RMSD_THRESH_A
from .qmmm_oracle import (
    STANDARD_AMINO_ACIDS,
    WATER_RESNAMES,
    BondChange,
    Structure,
    infer_reaction_center,
    parse_pdb,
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


def _is_reactive_residue(resname: str) -> bool:
    return resname not in STANDARD_AMINO_ACIDS and resname not in WATER_RESNAMES


@dataclass
class Level1Result:
    success: bool
    heavy_atom_rmsd_a: float | None  # candidate-A vs oracle-A, reactive block
    heavy_atom_rmsd_b: float | None
    reaction_center_distance_errors: list[float]  # |candidate - oracle| per BondChange
    bond_changes_used: list[BondChange]
    notes: list[str]
    # C-P3 typed status: distinguishes dataset condition (no heavy reaction
    # at endpoints — e.g. GCPII NLN glyco-Asn) from genuine geometry
    # failure. Pipelines should classify on this, not parse `notes`.
    status: str = "scored"  # scored / no_reaction_at_endpoints /
                            # oracle_no_reactive_block / matching_gap
    # C-P2 distinct pass fields: `success` is the conjunction of two
    # orthogonal gates. Exposing them separately lets a consumer tell
    # "reaction chemistry reproduced but conformer differs (expected by
    # the cross-method calibration)" from "reaction centre wrong (real
    # failure)". None == the gate could not be evaluated (no bond
    # located / no reactive block / unmatched candidate side).
    reaction_center_pass: bool | None = None  # geom_ok (rxn-centre dist)
    rmsd_pass: bool | None = None             # rmsd_ok (heavy-block RMSD)


def _block_keys(structure: Structure):
    """Build idx→key, key→idx for the *reactive block only* (non-protein,
    non-water). Bare ``(resname, canon-name)`` for unique-in-block atoms;
    ``(resname, canon-name, occurrence_ordinal)`` for the colliding ones
    (occurrence = running count within block file-order, identical between
    oracle and candidate when they share the same generation/order).

    Why hybrid: bare 2-tuple worked for substrate+cofactor blocks where
    every (resname, atom) is unique (bezA/COMT/VIM1) but silently first-
    wins-collapsed on multi-copy blocks (SHMT 108 atoms → 54 keys, GCPII
    239 → 63), so geometrically perfect candidates scored 17–32 A RMSD
    against themselves. Hybrid keeps the bare key for unique cases
    (bezA/COMT/VIM1 byte-identical to the previous behaviour) and adds
    ordinal disambiguation only where bare collides.
    """
    from collections import defaultdict

    bare = {}
    order = []
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for i, a in enumerate(structure.atoms):
        if not _is_reactive_residue(a.resname):
            continue
        k = (a.resname, _canon_name(a.name))
        bare[i] = k
        counts[k] += 1
        order.append(i)
    seen: dict[tuple[str, str], int] = defaultdict(int)
    idx_to_key: dict[int, tuple] = {}
    n_col = 0
    for i in order:
        k = bare[i]
        if counts[k] == 1:
            idx_to_key[i] = k
        else:
            seen[k] += 1
            idx_to_key[i] = (k[0], k[1], seen[k])
            n_col += 1
    key_to_idx = {v: k for k, v in idx_to_key.items()}
    return idx_to_key, key_to_idx, n_col


def _atom_key(atoms, idx: int) -> tuple[str, str]:
    """Legacy bare key (no block disambiguation). Use ``_block_keys`` for
    collision-safe lookup; kept for any external caller."""
    a = atoms[idx]
    return (a.resname, _canon_name(a.name))


def _index_by_key(structure: Structure) -> dict:
    """Collision-safe reactive-block lookup (delegates to ``_block_keys``)."""
    _, key_to_idx, _ = _block_keys(structure)
    return key_to_idx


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


def _heavy_block_rmsd(
    cand: Structure, oracle: Structure, indices_oracle: list[int]
) -> tuple[float | None, int]:
    """Kabsch-superposed RMSD over matched reactive-block atoms.

    The candidate and a QM/MM oracle live in unrelated coordinate frames
    (different MD snapshot / docking origin), so a raw-coordinate RMSD is a
    ~15 A frame artifact, not a geometry error. We superpose the matched
    reactive block (substrate + cofactor + metal) and report the intrinsic
    conformational disagreement. Also returns the unmatched-atom count so a
    name-mapping gap is not misread as a wrong structure.
    """
    oracle_idx_to_key, _, _ = _block_keys(oracle)
    _, cand_key_to_idx, _ = _block_keys(cand)
    cand_coords: list[np.ndarray] = []
    oracle_coords: list[np.ndarray] = []
    unmatched = 0
    for i in indices_oracle:
        key = oracle_idx_to_key.get(i)
        j = cand_key_to_idx.get(key) if key is not None else None
        if j is None or cand.atoms[j].element.upper() != oracle.atoms[i].element.upper():
            unmatched += 1
            continue
        cand_coords.append(cand.atoms[j].coord)
        oracle_coords.append(oracle.atoms[i].coord)
    if len(cand_coords) < 3:
        return None, unmatched
    return _kabsch_rmsd(np.array(cand_coords), np.array(oracle_coords)), unmatched


def evaluate_level1(
    candidate_a_pdb: Path | str,
    candidate_b_pdb: Path | str,
    oracle_a_pdb: Path | str,
    oracle_b_pdb: Path | str,
    *,
    rxn_center_thresh_a: float = DEFAULT_RXN_CENTER_RMSD_THRESH_A,
    heavy_atom_thresh_a: float = DEFAULT_HEAVY_ATOM_RMSD_THRESH_A,
) -> Level1Result:
    cand_a = parse_pdb(candidate_a_pdb)
    cand_b = parse_pdb(candidate_b_pdb)
    oracle_a = parse_pdb(oracle_a_pdb)
    oracle_b = parse_pdb(oracle_b_pdb)

    notes: list[str] = []
    block = select_reactive_block(oracle_a)
    if not block:
        notes.append("oracle has no non-protein heavy atoms; cannot infer rxn center")
        return Level1Result(
            False, None, None, [], [], notes,
            status="oracle_no_reactive_block",
            reaction_center_pass=None, rmsd_pass=None,
        )

    bonds = infer_reaction_center(oracle_a, oracle_b, indices=block)
    if not bonds:
        notes.append("no forming / breaking bond detected in oracle")

    oracle_a_idx_to_key, _, oracle_a_n_col = _block_keys(oracle_a)
    oracle_b_idx_to_key, _, _ = _block_keys(oracle_b)
    _, cand_a_lookup, _ = _block_keys(cand_a)
    _, cand_b_lookup, _ = _block_keys(cand_b)
    if oracle_a_n_col:
        notes.append(
            f"reactive block has {oracle_a_n_col} colliding bare-key atoms "
            "(multi-copy substrate / glycopeptide); using occurrence-ordinal "
            "disambiguation — assumes oracle and candidate share block order"
        )
    rxn_errors: list[float] = []
    bonds_used: list[BondChange] = []
    for bc in bonds:
        key_i = oracle_a_idx_to_key.get(bc.atom_i)
        key_j = oracle_a_idx_to_key.get(bc.atom_j)
        ai = cand_a_lookup.get(key_i)
        aj = cand_a_lookup.get(key_j)
        bi = cand_b_lookup.get(oracle_b_idx_to_key.get(bc.atom_i))
        bj = cand_b_lookup.get(oracle_b_idx_to_key.get(bc.atom_j))
        if None in (ai, aj, bi, bj):
            continue
        if any(candidate.element.upper() != reference.element.upper() for candidate, reference in (
            (cand_a.atoms[ai], oracle_a.atoms[bc.atom_i]),
            (cand_a.atoms[aj], oracle_a.atoms[bc.atom_j]),
            (cand_b.atoms[bi], oracle_b.atoms[bc.atom_i]),
            (cand_b.atoms[bj], oracle_b.atoms[bc.atom_j]),
        )):
            continue
        cand_da = float(np.linalg.norm(cand_a.atoms[ai].coord - cand_a.atoms[aj].coord))
        cand_db = float(np.linalg.norm(cand_b.atoms[bi].coord - cand_b.atoms[bj].coord))
        rxn_errors.append(abs(cand_da - bc.distance_a))
        rxn_errors.append(abs(cand_db - bc.distance_b))
        bonds_used.append(bc)

    rmsd_a, unmatched_a = _heavy_block_rmsd(cand_a, oracle_a, block)
    block_b = select_reactive_block(oracle_b)
    rmsd_b, unmatched_b = _heavy_block_rmsd(cand_b, oracle_b, block_b)
    if unmatched_a or unmatched_b:
        notes.append(
            f"{unmatched_a}/{len(block)} (A) and {unmatched_b}/{len(block_b)} (B) "
            "oracle reactive-block atoms had no (resname, canonical-name) match "
            "with matching element in the candidate; comparison is incomplete"
        )
    if bonds and not bonds_used:
        notes.append(
            "no oracle reaction-centre bond could be located in the candidate "
            "by atom name; reaction-centre error not evaluated (matching gap, "
            "not necessarily a wrong structure)"
        )

    geom_ok = bool(rxn_errors) and max(rxn_errors) <= rxn_center_thresh_a
    rmsd_ok = (
        rmsd_a is not None
        and rmsd_b is not None
        and rmsd_a <= heavy_atom_thresh_a
        and rmsd_b <= heavy_atom_thresh_a
    )
    complete_center = len(bonds_used) == len(bonds)
    complete_block = not (unmatched_a or unmatched_b)
    if not complete_center:
        notes.append(f"only {len(bonds_used)}/{len(bonds)} reaction-centre bonds matched; unassessed")
    success = geom_ok and rmsd_ok and complete_center and complete_block

    # Overall acceptance requires complete centre and block comparisons.
    if not bonds:
        status = "no_reaction_at_endpoints"   # GCPII-class (NLN 17.7 A)
    elif not complete_center or not complete_block:
        status = "matching_gap"
    else:
        status = "scored"

    # A partial RMSD or partial bond comparison is diagnostic only.
    rxn_pass: bool | None = geom_ok if rxn_errors and complete_center else None
    rmsd_pass_val: bool | None = (
        rmsd_ok if complete_block and (rmsd_a is not None and rmsd_b is not None) else None
    )

    return Level1Result(
        success, rmsd_a, rmsd_b, rxn_errors, bonds_used, notes,
        status=status,
        reaction_center_pass=rxn_pass, rmsd_pass=rmsd_pass_val,
    )
