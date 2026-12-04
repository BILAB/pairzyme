"""Integration test: bezA edge1 (R → IM via TS1, methyl transfer from SAM CE to GPP C7).

Skipped unless `ENZYRXPAIR_QMMM_DIR` env var points to a directory with
the QMMM/ layout. CI does not set this; run locally with:
    ENZYRXPAIR_QMMM_DIR=/path/to/QMMM \\
      pytest -q tests/integration -m integration
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from enzyrxpair.validation.qmmm_oracle import (
    infer_reaction_center,
    parse_pdb,
    select_reactive_block,
)
from enzyrxpair.validation.reaction_success import evaluate_level1


_QMMM = os.environ.get("ENZYRXPAIR_QMMM_DIR")
pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def bezA_edge1() -> tuple[Path, Path]:
    if not _QMMM:
        pytest.skip("ENZYRXPAIR_QMMM_DIR not set")
    base = Path(_QMMM) / "bezA" / "model"
    R = base / "1.R.pdb"
    IM = base / "3.IM.pdb"
    if not (R.exists() and IM.exists()):
        pytest.skip("bezA model PDBs not found")
    return R, IM


def test_parse_bezA_R_pdb(bezA_edge1: tuple[Path, Path]) -> None:
    R, _ = bezA_edge1
    struct = parse_pdb(R)
    assert len(struct.atoms) > 5000
    resnames = {a.resname for a in struct.atoms}
    assert {"GPP", "SAM", "MG"}.issubset(resnames)


def test_bezA_edge1_reaction_center_contains_methyl_transfer(
    bezA_edge1: tuple[Path, Path],
) -> None:
    """Methyl transfer R → IM: SAM CE distance to its own SD grows (breaking),
    distance to GPP carbon shrinks (forming).
    """
    R, IM = bezA_edge1
    a = parse_pdb(R)
    b = parse_pdb(IM)
    block = select_reactive_block(a)
    bonds = infer_reaction_center(a, b, indices=block)
    assert bonds, "no reaction center detected for bezA edge1"
    # Expect at least one breaking bond involving SAM and one forming bond
    # involving GPP.
    breaking = [bc for bc in bonds if bc.kind == "breaking"]
    forming = [bc for bc in bonds if bc.kind == "forming"]
    assert breaking, "no breaking bond"
    assert forming, "no forming bond"
    sam_break = [
        bc
        for bc in breaking
        if "SAM" in {a.atoms[bc.atom_i].resname, a.atoms[bc.atom_j].resname}
    ]
    assert sam_break, f"no SAM-involving breaking bond; bonds={bonds}"
    gpp_form = [
        bc
        for bc in forming
        if "GPP" in {a.atoms[bc.atom_i].resname, a.atoms[bc.atom_j].resname}
    ]
    assert gpp_form, f"no GPP-involving forming bond; bonds={bonds}"


def test_bezA_edge1_oracle_self_compare_succeeds(bezA_edge1: tuple[Path, Path]) -> None:
    """Trivial: comparing oracle to itself should yield success (RMSD=0)."""
    R, IM = bezA_edge1
    res = evaluate_level1(R, IM, R, IM)
    assert res.success, f"self-compare failed; result={res}"
    assert res.heavy_atom_rmsd_a == pytest.approx(0.0, abs=1e-6)
    assert res.heavy_atom_rmsd_b == pytest.approx(0.0, abs=1e-6)
