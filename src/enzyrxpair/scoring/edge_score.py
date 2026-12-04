"""Edge-level score: how well a (state_a, state_b) candidate pair reproduces
the oracle reaction-center geometry. Used both for ranking candidates and as
the primary signal for Level 1 success.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..defaults import DEFAULT_WEIGHTS
from ..validation.qmmm_oracle import (
    BondChange,
    Structure,
    infer_reaction_center,
    select_reactive_block,
)


@dataclass
class EdgeScoreBreakdown:
    reaction_geometry: float
    pair_consistency: float
    mapping_prior: float
    total: float


def reaction_geometry_error(
    candidate_a: Structure,
    candidate_b: Structure,
    bonds: list[BondChange],
    oracle_a: Structure,
) -> float:
    """For each oracle BondChange, look up the same atom pair in the candidate
    by (resname, atom name, resseq, chain) and accumulate squared distance
    error.
    """
    if not bonds:
        return 0.0

    def lookup(structure: Structure) -> dict[tuple[str, str, int, str], int]:
        return {
            (a.resname, a.name, a.resseq, a.chain): i
            for i, a in enumerate(structure.atoms)
        }

    cand_a_lookup = lookup(candidate_a)
    cand_b_lookup = lookup(candidate_b)
    out = 0.0
    counted = 0
    for bc in bonds:
        ai = oracle_a.atoms[bc.atom_i]
        aj = oracle_a.atoms[bc.atom_j]
        key_i = (ai.resname, ai.name, ai.resseq, ai.chain)
        key_j = (aj.resname, aj.name, aj.resseq, aj.chain)
        ci = cand_a_lookup.get(key_i)
        cj = cand_a_lookup.get(key_j)
        cii = cand_b_lookup.get(key_i)
        cjj = cand_b_lookup.get(key_j)
        if None in (ci, cj, cii, cjj):
            continue
        cand_da = float(
            np.linalg.norm(candidate_a.atoms[ci].coord - candidate_a.atoms[cj].coord)
        )
        cand_db = float(
            np.linalg.norm(candidate_b.atoms[cii].coord - candidate_b.atoms[cjj].coord)
        )
        out += (cand_da - bc.distance_a) ** 2 + (cand_db - bc.distance_b) ** 2
        counted += 1
    if counted == 0:
        return 0.0
    return out / counted


def pair_consistency_error(candidate_a: Structure, candidate_b: Structure) -> float:
    """Centroid shift between candidate_a and candidate_b over atoms shared
    by (resname, name, resseq, chain) identity.
    """
    a_idx_map = {
        (x.resname, x.name, x.resseq, x.chain): i
        for i, x in enumerate(candidate_a.atoms)
    }
    b_idx_map = {
        (x.resname, x.name, x.resseq, x.chain): i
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
    block = select_reactive_block(oracle_a)
    bonds = infer_reaction_center(oracle_a, oracle_b, indices=block)
    w = (weights or DEFAULT_WEIGHTS)["edge"]
    geom = w["reaction_geometry"] * reaction_geometry_error(
        candidate_a, candidate_b, bonds, oracle_a
    )
    cons = w["pair_consistency"] * pair_consistency_error(candidate_a, candidate_b)
    prior = w["mapping_prior"] * (1.0 - mapping_confidence)
    return EdgeScoreBreakdown(geom, cons, prior, geom + cons + prior)
