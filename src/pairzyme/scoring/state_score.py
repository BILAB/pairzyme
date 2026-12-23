"""State-level pose score: a small set of geometric heuristics that combine
into a single number for downstream ranking. Logic is kept transparent — no
ML, no learned weights.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..defaults import DEFAULT_WEIGHTS
from ..validation.qmmm_oracle import Structure


@dataclass
class StateScoreBreakdown:
    docking: float
    clash: float
    af3_locator: float
    catalytic_geometry: float
    metal_coordination: float
    total: float


def _ligand_heavy_indices(structure: Structure, ligand_resnames: list[str]) -> list[int]:
    return [
        i
        for i, a in enumerate(structure.atoms)
        if a.resname in ligand_resnames and a.is_heavy
    ]


def _min_pair_distance(coords_a: np.ndarray, coords_b: np.ndarray) -> float:
    if len(coords_a) == 0 or len(coords_b) == 0:
        return float("inf")
    diff = coords_a[:, None, :] - coords_b[None, :, :]
    return float(np.min(np.linalg.norm(diff, axis=-1)))


def _clash_term(
    structure: Structure,
    ligand_idx: list[int],
    *,
    clash_thresh: float = 1.7,
) -> float:
    """Counts heavy-atom clashes (ligand vs scaffold) closer than `clash_thresh`."""
    if not ligand_idx:
        return 0.0
    scaffold_idx = [i for i in range(len(structure.atoms)) if i not in set(ligand_idx)]
    if not scaffold_idx:
        return 0.0
    lc = structure.coords(ligand_idx)
    sc_atoms = [structure.atoms[i] for i in scaffold_idx if structure.atoms[i].is_heavy]
    if not sc_atoms:
        return 0.0
    sc = np.array([a.coord for a in sc_atoms], dtype=np.float64)
    diff = lc[:, None, :] - sc[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    n_clash = int(np.sum(dist < clash_thresh))
    return float(n_clash)


def _af3_locator_term(
    candidate: Structure,
    candidate_ligand_idx: list[int],
    af3_pocket_centroid: tuple[float, float, float] | None,
) -> float:
    """Distance from candidate ligand centroid to AF3 pocket centroid (lower is better)."""
    if af3_pocket_centroid is None or not candidate_ligand_idx:
        return 0.0
    coords = candidate.coords(candidate_ligand_idx)
    centroid = coords.mean(axis=0)
    target = np.array(af3_pocket_centroid, dtype=np.float64)
    return float(np.linalg.norm(centroid - target))


def _catalytic_term(
    structure: Structure,
    ligand_idx: list[int],
    catalytic_residue_keys: list[tuple[str, int]],
    *,
    target_distance: float = 4.0,
) -> float:
    """For each catalytic residue, take the minimum heavy-atom distance to the
    ligand and accumulate squared deviations from `target_distance`.
    """
    if not ligand_idx or not catalytic_residue_keys:
        return 0.0
    lc = structure.coords(ligand_idx)
    out = 0.0
    for chain, resseq in catalytic_residue_keys:
        idx = [
            i
            for i, a in enumerate(structure.atoms)
            if a.chain == chain and a.resseq == resseq and a.is_heavy
        ]
        if not idx:
            continue
        rc = structure.coords(idx)
        d = _min_pair_distance(lc, rc)
        out += (d - target_distance) ** 2
    return out


def _metal_coordination_term(
    structure: Structure,
    ligand_idx: list[int],
    metal_resnames: list[str],
    *,
    coord_distance: float | None = None,
) -> float:
    """Count of ligand heavy atoms within `coord_distance` of any metal."""
    from ..defaults import DEFAULT_METAL_COORD_CUTOFF_A

    if coord_distance is None:
        coord_distance = DEFAULT_METAL_COORD_CUTOFF_A
    metal_idx = [
        i for i, a in enumerate(structure.atoms) if a.resname in metal_resnames and a.is_heavy
    ]
    if not ligand_idx or not metal_idx:
        return 0.0
    lc = structure.coords(ligand_idx)
    mc = structure.coords(metal_idx)
    diff = lc[:, None, :] - mc[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    return float(np.count_nonzero((dist < coord_distance).any(axis=1)))


def score_state(
    structure: Structure,
    *,
    ligand_resnames: list[str],
    docking_score: float = 0.0,
    af3_pocket_centroid: tuple[float, float, float] | None = None,
    catalytic_residue_keys: list[tuple[str, int]] | None = None,
    metal_resnames: list[str] | None = None,
    weights: dict[str, dict[str, float]] | None = None,
) -> StateScoreBreakdown:
    """Compute a State-level score breakdown. Lower total = better."""
    w = (weights or DEFAULT_WEIGHTS)["state"]
    ligand_idx = _ligand_heavy_indices(structure, ligand_resnames)
    docking = w["docking"] * docking_score
    clash = w["clash"] * _clash_term(structure, ligand_idx)
    af3 = w["af3_locator"] * _af3_locator_term(structure, ligand_idx, af3_pocket_centroid)
    cat = w["catalytic_geometry"] * _catalytic_term(
        structure, ligand_idx, catalytic_residue_keys or []
    )
    met = w["metal_coordination"] * _metal_coordination_term(
        structure, ligand_idx, metal_resnames or []
    )
    total = docking + clash + af3 + cat - met  # metal coord is a *bonus* (subtract)
    return StateScoreBreakdown(docking, clash, af3, cat, met, total)


__all__ = ["StateScoreBreakdown", "score_state"]
