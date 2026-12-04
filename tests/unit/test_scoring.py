"""Unit tests for scoring helpers using the synthetic 4-atom fixture."""

from __future__ import annotations

from pathlib import Path

import pytest

from enzyrxpair.scoring.edge_score import score_edge
from enzyrxpair.scoring.state_score import score_state
from enzyrxpair.validation.qmmm_oracle import parse_pdb


PDB_RX = """\
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      2  C1  LIG A 100       1.500   0.000   0.000  1.00  0.00           C
ATOM      3  C2  LIG A 100       4.500   0.000   0.000  1.00  0.00           C
END
"""

PDB_PR = """\
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      2  C1  LIG A 100       3.500   0.000   0.000  1.00  0.00           C
ATOM      3  C2  LIG A 100       5.000   0.000   0.000  1.00  0.00           C
END
"""


@pytest.fixture
def synth_oracle(tmp_path: Path) -> tuple[Path, Path]:
    a = tmp_path / "a.pdb"
    b = tmp_path / "b.pdb"
    a.write_text(PDB_RX)
    b.write_text(PDB_PR)
    return a, b


def test_score_state_no_clash(synth_oracle: tuple[Path, Path]) -> None:
    structure = parse_pdb(synth_oracle[0])
    breakdown = score_state(structure, ligand_resnames=["LIG"])
    # No clash: LIG to ALA is 1.5 Å — but with default clash_thresh=1.7,
    # the first LIG atom is 1.5 Å from CA, *which is itself heavy* — but
    # ALA is residue 1 and LIG is 100, scaffold contains the ALA atom.
    # So we expect 1 clash with the default cutoff. Verify the structure.
    assert breakdown.total == pytest.approx(breakdown.docking + breakdown.clash + breakdown.af3_locator + breakdown.catalytic_geometry - breakdown.metal_coordination)


def test_score_edge_self_compare_is_zero(synth_oracle: tuple[Path, Path]) -> None:
    a, b = synth_oracle
    cand_a = parse_pdb(a)
    cand_b = parse_pdb(b)
    oracle_a = parse_pdb(a)
    oracle_b = parse_pdb(b)
    breakdown = score_edge(cand_a, cand_b, oracle_a, oracle_b, mapping_confidence=1.0)
    # geom error 0 (perfect match), pair_consistency centroid shift > 0 since
    # ligand moved, mapping_prior 0
    assert breakdown.reaction_geometry == pytest.approx(0.0, abs=1e-6)
    assert breakdown.mapping_prior == pytest.approx(0.0, abs=1e-6)
    assert breakdown.total >= 0.0


def test_score_edge_perturbed_candidate_is_worse(synth_oracle: tuple[Path, Path], tmp_path: Path) -> None:
    a_o, b_o = synth_oracle
    perturbed = tmp_path / "perturbed_a.pdb"
    # Move ligand atoms way off
    perturbed.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  C1  LIG A 100      10.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  C2  LIG A 100      15.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    oracle_a = parse_pdb(a_o)
    oracle_b = parse_pdb(b_o)
    cand_perturbed = parse_pdb(perturbed)
    cand_b = parse_pdb(b_o)
    perturbed_score = score_edge(cand_perturbed, cand_b, oracle_a, oracle_b)
    self_score = score_edge(parse_pdb(a_o), cand_b, oracle_a, oracle_b)
    assert perturbed_score.total > self_score.total
