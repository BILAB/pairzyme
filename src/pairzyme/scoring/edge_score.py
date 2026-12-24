"""Edge-level score: how well a (state_a, state_b) candidate pair reproduces
the oracle reaction-center geometry. Used both for ranking candidates and as
the primary signal for Level 1 success.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from ..defaults import DEFAULT_WEIGHTS
from ..validation.qmmm_oracle import (
    BondChange,
    Structure,
    infer_reaction_center,
    reacting_water_residues,
    select_reactive_block,
)


@dataclass
class EdgeScoreBreakdown:
    reaction_geometry: float | None
    pair_consistency: float
    mapping_prior: float
    total: float
    missing_bonds: int = 0


def _key(atom):
    return atom.residue_key, atom.resname, atom.name, atom.element.upper()


def reaction_geometry_error(
    candidate_a: Structure,
    candidate_b: Structure,
    bonds: list[BondChange],
    oracle_a: Structure,
    oracle_b: Structure | None = None,
) -> float | None:
    """Return mean squared distance error when every bond can be measured."""
    return _reaction_geometry(candidate_a, candidate_b, bonds, oracle_a, oracle_b or oracle_a)[0]


def _reaction_geometry(candidate_a, candidate_b, bonds, oracle_a, oracle_b):
    def coordinates(structure):
        counts = Counter(_key(atom) for atom in structure.atoms)
        return {_key(atom): atom.coord for atom in structure.atoms if counts[_key(atom)] == 1}

    cand_a, cand_b = coordinates(candidate_a), coordinates(candidate_b)
    error = 0.0
    missing = 0
    for bond in bonds:
        i, j = bond.atom_i, bond.atom_j
        ai, aj = (cand_a.get(_key(oracle_a.atoms[k])) for k in (i, j))
        bi, bj = (cand_b.get(_key(oracle_b.atoms[k])) for k in (i, j))
        if any(xyz is None for xyz in (ai, aj, bi, bj)):
            missing += 1
            continue
        da = np.linalg.norm(ai - aj)
        db = np.linalg.norm(bi - bj)
        error += (da - bond.distance_a) ** 2 + (db - bond.distance_b) ** 2
    return (float(error / len(bonds)) if bonds and not missing else None), missing


def pair_consistency_error(candidate_a: Structure, candidate_b: Structure) -> float:
    """Centroid shift between candidate_a and candidate_b over atoms shared
    by (resname, name, resseq, chain) identity.
    """
    a_idx_map = {
        _key(x): i
        for i, x in enumerate(candidate_a.atoms)
    }
    b_idx_map = {
        _key(x): i
        for i, x in enumerate(candidate_b.atoms)
    }
    common = set(a_idx_map) & set(b_idx_map)
    if not common:
        return 0.0
    pairs_a = [candidate_a.atoms[a_idx_map[k]].coord for k in common]
    pairs_b = [candidate_b.atoms[b_idx_map[k]].coord for k in common]
    diff = np.array(pairs_a) - np.array(pairs_b)
    return float(np.linalg.norm(diff.mean(axis=0)))


def score_edge(
    candidate_a: Structure,
    candidate_b: Structure,
    oracle_a: Structure,
    oracle_b: Structure,
    *,
    mapping_confidence: float = 1.0,
    weights: dict[str, dict[str, float]] | None = None,
) -> EdgeScoreBreakdown:
    if len(oracle_a.atoms) != len(oracle_b.atoms):
        raise ValueError("reference endpoints must have equal atom counts and preserved atom order")
    block = select_reactive_block(oracle_a, reactive_residues=reacting_water_residues(oracle_a, oracle_b))
    bonds = infer_reaction_center(oracle_a, oracle_b, indices=block)
    w = (weights or DEFAULT_WEIGHTS)["edge"]
    error, missing = _reaction_geometry(candidate_a, candidate_b, bonds, oracle_a, oracle_b)
    geom = w["reaction_geometry"] * error if error is not None else None
    cons = w["pair_consistency"] * pair_consistency_error(candidate_a, candidate_b)
    prior = w["mapping_prior"] * (1.0 - mapping_confidence)
    total = (geom or 0.0) + cons + prior
    return EdgeScoreBreakdown(geom, cons, prior, total, missing)
