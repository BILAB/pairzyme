"""Rank a set of candidate (state_a, state_b) pairs against an oracle edge."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..validation.qmmm_oracle import parse_pdb
from .edge_score import EdgeScoreBreakdown, score_edge


@dataclass
class RankedCandidate:
    candidate_id: str
    candidate_a: Path
    candidate_b: Path
    edge_score: EdgeScoreBreakdown


def rank_candidates(
    candidates: list[tuple[str, Path, Path]],
    oracle_a_pdb: Path,
    oracle_b_pdb: Path,
    *,
    mapping_confidence: float = 1.0,
) -> list[RankedCandidate]:
    """Sort candidates by edge_score.total ascending (lowest = best)."""
    oracle_a = parse_pdb(oracle_a_pdb)
    oracle_b = parse_pdb(oracle_b_pdb)
    out: list[RankedCandidate] = []
    for cid, a_path, b_path in candidates:
        cand_a = parse_pdb(a_path)
        cand_b = parse_pdb(b_path)
        breakdown = score_edge(
            cand_a, cand_b, oracle_a, oracle_b, mapping_confidence=mapping_confidence
        )
        out.append(RankedCandidate(cid, a_path, b_path, breakdown))
    out.sort(key=lambda x: (x.edge_score.missing_bonds > 0, x.edge_score.total))
    return out
