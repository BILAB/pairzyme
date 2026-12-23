"""Global path-level consistency: centroid spread, contact continuity,
mapping-path consistency. Used as a tie-breaker on top of beam_search totals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..defaults import DEFAULT_WEIGHTS
from ..validation.qmmm_oracle import (
    STANDARD_AMINO_ACIDS,
    Structure,
    select_reactive_block,
)


@dataclass
class GlobalPathScoreBreakdown:
    centroid_spread: float
    contact_continuity: float
    mapping_path_consistency: float
    total: float


def _centroid_of_block(structure: Structure, indices: list[int]) -> np.ndarray | None:
    if not indices:
        return None
    return structure.coords(indices).mean(axis=0)


def centroid_spread(states: list[Structure]) -> float:
    """Largest pairwise centroid distance across the path's reactive blocks."""
    centroids = []
    for s in states:
        block = select_reactive_block(s)
        c = _centroid_of_block(s, block)
        if c is not None:
            centroids.append(c)
    if len(centroids) < 2:
        return 0.0
    arr = np.array(centroids)
    diff = arr[:, None, :] - arr[None, :, :]
    return float(np.linalg.norm(diff, axis=-1).max())


def contact_continuity(states: list[Structure], *, contact_cutoff: float = 4.5) -> float:
    """Jaccard-like discontinuity penalty over consecutive contact sets."""
    if len(states) < 2:
        return 0.0

    def contacts(structure: Structure) -> set[tuple[str, int]]:
        block = select_reactive_block(structure)
        if not block:
            return set()
        ligand_coords = structure.coords(block)
        protein_atoms = [
            (i, structure.atoms[i])
            for i in range(len(structure.atoms))
            if structure.atoms[i].resname in STANDARD_AMINO_ACIDS
            and structure.atoms[i].is_heavy
        ]
        if not protein_atoms:
            return set()
        protein_coords = np.array([a.coord for _, a in protein_atoms])
        diff = ligand_coords[:, None, :] - protein_coords[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        close = np.where(dist.min(axis=0) < contact_cutoff)[0]
        return {(protein_atoms[k][1].resname, protein_atoms[k][1].resseq) for k in close}

    contact_sets = [contacts(s) for s in states]
    discontinuity = 0.0
    for left, right in zip(contact_sets[:-1], contact_sets[1:], strict=False):
        if not left and not right:
            continue
        union = len(left | right)
        intersection = len(left & right)
        if union == 0:
            continue
        discontinuity += 1.0 - (intersection / union)
    return discontinuity


def mapping_path_consistency_penalty(edges_have_bond_changes: list[bool]) -> float:
    """Edges where AAM produced no bond change are treated as suspicious."""
    if not edges_have_bond_changes:
        return 0.0
    n_bad = sum(1 for ok in edges_have_bond_changes if not ok)
    return float(n_bad)


def score_path_global(
    states: list[Structure],
    *,
    edges_have_bond_changes: list[bool] | None = None,
    weights: dict[str, dict[str, float]] | None = None,
) -> GlobalPathScoreBreakdown:
    w = (weights or DEFAULT_WEIGHTS)["global_"]
    spread = w["centroid_spread"] * centroid_spread(states)
    cont = w["contact_continuity"] * contact_continuity(states)
    mapping = w["mapping_path_consistency"] * mapping_path_consistency_penalty(
        edges_have_bond_changes or []
    )
    return GlobalPathScoreBreakdown(spread, cont, mapping, spread + cont + mapping)
