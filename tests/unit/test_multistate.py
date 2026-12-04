"""Unit tests for beam_search + path_score (synthetic 4-atom variants)."""

from __future__ import annotations

from pathlib import Path

import pytest

from enzyrxpair.scoring.beam_search import beam_search_paths
from enzyrxpair.scoring.path_score import (
    centroid_spread,
    contact_continuity,
    mapping_path_consistency_penalty,
    score_path_global,
)
from enzyrxpair.validation.qmmm_oracle import parse_pdb


PDB_TEMPLATE = """\
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      2  C1  LIG A 100     {x1:7.3f}   0.000   0.000  1.00  0.00           C
ATOM      3  C2  LIG A 100     {x2:7.3f}   0.000   0.000  1.00  0.00           C
END
"""


def _make_pdb(tmp_path: Path, name: str, x1: float, x2: float) -> Path:
    p = tmp_path / name
    p.write_text(PDB_TEMPLATE.format(x1=x1, x2=x2))
    return p


def test_beam_search_picks_correct_path(tmp_path: Path) -> None:
    oracle_r = _make_pdb(tmp_path, "or_r.pdb", 1.5, 4.5)
    oracle_im = _make_pdb(tmp_path, "or_im.pdb", 2.5, 4.0)
    oracle_p = _make_pdb(tmp_path, "or_p.pdb", 3.5, 5.0)
    # Candidate pools with one good R, IM, P near oracle and one bad
    r_good = _make_pdb(tmp_path, "r_good.pdb", 1.5, 4.5)
    r_bad = _make_pdb(tmp_path, "r_bad.pdb", 8.0, 12.0)
    im_good = _make_pdb(tmp_path, "im_good.pdb", 2.5, 4.0)
    im_bad = _make_pdb(tmp_path, "im_bad.pdb", 10.0, 11.0)
    p_good = _make_pdb(tmp_path, "p_good.pdb", 3.5, 5.0)
    p_bad = _make_pdb(tmp_path, "p_bad.pdb", 12.0, 15.0)

    paths = beam_search_paths(
        r_poses=[r_good, r_bad],
        im_poses=[im_good, im_bad],
        p_poses=[p_good, p_bad],
        oracle_r=oracle_r,
        oracle_im=oracle_im,
        oracle_p=oracle_p,
        beam_size=2,
        pose_top_k=2,
    )
    assert paths
    best = paths[0]
    assert best.r_pdb == r_good
    assert best.im_pdb == im_good
    assert best.p_pdb == p_good
    # The worst path has all bad poses, which should rank last
    assert paths[-1].total >= paths[0].total


def test_centroid_spread_and_continuity(tmp_path: Path) -> None:
    s1 = parse_pdb(_make_pdb(tmp_path, "s1.pdb", 1.0, 2.0))
    s2 = parse_pdb(_make_pdb(tmp_path, "s2.pdb", 1.5, 2.5))
    s3 = parse_pdb(_make_pdb(tmp_path, "s3.pdb", 5.0, 6.0))
    assert centroid_spread([s1, s2, s3]) == pytest.approx(4.0, abs=1e-3)
    # ALA at origin is within 4.5 Å of LIG in s1 / s2 but not s3, so the
    # contact set drops between s2 and s3 — discontinuity = 1.0.
    assert contact_continuity([s1, s2, s3]) == pytest.approx(1.0, abs=1e-6)


def test_mapping_path_consistency_penalty_counts_failures() -> None:
    assert mapping_path_consistency_penalty([True, True, True]) == 0.0
    assert mapping_path_consistency_penalty([True, False, True]) == 1.0
    assert mapping_path_consistency_penalty([]) == 0.0


def test_score_path_global_combines_terms(tmp_path: Path) -> None:
    s1 = parse_pdb(_make_pdb(tmp_path, "g1.pdb", 1.0, 2.0))
    s2 = parse_pdb(_make_pdb(tmp_path, "g2.pdb", 5.0, 6.0))
    breakdown = score_path_global(
        [s1, s2], edges_have_bond_changes=[False]  # one suspicious edge
    )
    assert breakdown.mapping_path_consistency > 0
    assert breakdown.centroid_spread > 0
    assert breakdown.total == pytest.approx(
        breakdown.centroid_spread
        + breakdown.contact_continuity
        + breakdown.mapping_path_consistency
    )
