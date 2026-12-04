"""Composite pair score for cross-product R/P pair selection.

A pair :math:`(r, p)` is scored as

.. math::

    S = w_\\text{rmsd}\\, \\mathrm{RMSD}_\\text{lig}(r, p)
        + w_\\text{react}\\, \\sum |d - d_\\text{target}|
        + w_\\text{clash}\\, (n_\\text{clash}^R + n_\\text{clash}^P)

after rigid-body Kabsch alignment of P's protein backbone onto R's. The clash
term is opt-in (default weight 0) since pose-pool members are typically
clash-filtered upstream.

Distance targets and weights come from :mod:`enzyrxpair.defaults`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..defaults import (
    DEFAULT_PAIR_SEARCH_BOND_TARGET_A,
    DEFAULT_PAIR_SEARCH_NAC_TARGET_A,
    DEFAULT_PAIR_SEARCH_W_CLASH,
    DEFAULT_PAIR_SEARCH_W_REACT,
    DEFAULT_PAIR_SEARCH_W_RMSD,
)
from ..scoring.pair_reactive import AtomPair, compute_pair_reactive_deviation, load_atom_pairs_from_map
from .enumerate import PoseRecord, _corresponding_keys, _identity_atoms


@dataclass(frozen=True)
class PairScore:
    """Decomposed score for a (R, P) pose pair."""

    total: float
    rmsd: float
    react_deviation: float
    clash: float
    rotation: np.ndarray  # (3, 3) mapping P frame → R frame
    translation: np.ndarray  # (3,)


def _kabsch_transform(
    r_receptor_pdb: Path, p_receptor_pdb: Path
) -> tuple[np.ndarray, np.ndarray]:
    """CA-only Kabsch from P receptor frame to R receptor frame.

    Match unique CA identities before Kabsch; retain the minimum of 30 pairs.
    """
    r_atoms = _identity_atoms(r_receptor_pdb.read_text().splitlines(), ca_only=True)
    p_atoms = _identity_atoms(p_receptor_pdb.read_text().splitlines(), ca_only=True)
    keys = _corresponding_keys(r_atoms, p_atoms)
    if len(keys) < 30:
        raise ValueError("pair score: backbone alignment requires at least 30 unique CA pairs")
    r_xyz = np.array([r_atoms[key][1] for key in keys])
    p_xyz = np.array([p_atoms[key][1] for key in keys])
    r_center, p_center = r_xyz.mean(axis=0), p_xyz.mean(axis=0)
    u, _s, vt = np.linalg.svd((p_xyz - p_center).T @ (r_xyz - r_center))
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0:
        vt[-1] *= -1
        rot = vt.T @ u.T
    trans = r_center - rot @ p_center
    return rot, trans


def _reactive_deviation(r: PoseRecord, p: PoseRecord, map_json_path: Path,
                        atom_pairs: list[AtomPair] | None,
                        nac_target_a: float, bond_target_a: float) -> float:
    pairs = atom_pairs if atom_pairs is not None else load_atom_pairs_from_map(map_json_path)
    if not pairs:
        # AAM indices in a SMILES do not establish a PDB-row binding. Do not
        # delegate to the index-based fallback without that missing provenance.
        mapping = json.loads(map_json_path.read_text())
        if mapping.get("bond_changes"):
            raise ValueError(
                "pair score: AAM reactive indices lack authoritative PDB atom-name bindings; "
                "provide bond_changes_named or --bond-atoms with unique native names"
            )
        return float("nan")
    for pose in (r, p):
        atoms = _identity_atoms(pose.complex_pdb.read_text().splitlines())
        for pair in pairs:
            for resname, name in pair:
                matches = [key for key, (line, _xyz) in atoms.items()
                           if line[17:20].strip() == resname and key[3] == name]
                if len(matches) != 1:
                    raise ValueError(
                        f"pair score: {pose.state} reactive atom {resname}/{name} has "
                        f"{len(matches)} matches; require one unique native identity"
                    )
    # Only the verified name path is allowed here, never SMILES/PDB row indices.
    react = compute_pair_reactive_deviation(
        r.complex_pdb, p.complex_pdb, map_json_path,
        nac_target_a=nac_target_a, bond_target_a=bond_target_a, atom_pairs=pairs,
    )
    return float(react["deviation"])


def _apply_transform(xyz: np.ndarray, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    return xyz @ rot.T + trans


def _rmsd(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or a.size == 0:
        return float("nan")
    return float(np.sqrt(((a - b) ** 2).sum(axis=1).mean()))


def pair_score(
    r: PoseRecord,
    p: PoseRecord,
    map_json_path: Path,
    *,
    w_rmsd: float = DEFAULT_PAIR_SEARCH_W_RMSD,
    w_react: float = DEFAULT_PAIR_SEARCH_W_REACT,
    w_clash: float = DEFAULT_PAIR_SEARCH_W_CLASH,
    nac_target_a: float = DEFAULT_PAIR_SEARCH_NAC_TARGET_A,
    bond_target_a: float = DEFAULT_PAIR_SEARCH_BOND_TARGET_A,
    clash_r: float = 0.0,
    clash_p: float = 0.0,
    atom_pairs: list[AtomPair] | None = None,
) -> PairScore:
    """Composite score for one candidate (R, P) pose pair.

    The P pose's ligand coordinates are rigidly transformed to R's receptor
    frame before RMSD evaluation. The reactive deviation is computed in each
    pose's native frame (distances are frame-invariant).

    Full unique heavy-atom identity correspondence is required on each pose's
    ligand chain. ``atom_pairs`` (or ``bond_changes_named``) must resolve each
    reactive atom uniquely. Numeric AAM indices alone are not PDB provenance.
    """
    r_atoms = _identity_atoms(r.complex_pdb.read_text().splitlines(), chain=r.ligand_chain, heavy_only=True)
    p_atoms = _identity_atoms(p.complex_pdb.read_text().splitlines(), chain=p.ligand_chain, heavy_only=True)
    keys = _corresponding_keys(r_atoms, p_atoms)
    rot, trans = _kabsch_transform(r.receptor_pdb, p.receptor_pdb)
    r_xyz = np.array([r_atoms[key][1] for key in keys])
    p_xyz = np.array([p_atoms[key][1] for key in keys])
    rmsd = _rmsd(r_xyz, _apply_transform(p_xyz, rot, trans))
    dev = _reactive_deviation(r, p, map_json_path, atom_pairs, nac_target_a, bond_target_a)
    if math.isnan(rmsd):
        total = float("inf")
    else:
        total = (
            w_rmsd * rmsd
            + w_react * (dev if not math.isnan(dev) else 1e6)
            + w_clash * (clash_r + clash_p)
        )
    return PairScore(
        total=total,
        rmsd=rmsd,
        react_deviation=dev,
        clash=clash_r + clash_p,
        rotation=rot,
        translation=trans,
    )
